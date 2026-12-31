// macOS platform helpers: QoS, RAM detection, AMX GEMM wrappers and ImageIO decoding.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <IOKit/IOKitLib.h>
#import <Security/Security.h>
#import <pthread/qos.h>
#import <sys/sysctl.h>
#import <sys/statvfs.h>
#import <mach/mach.h>
#import <mach/task_info.h>
#import <malloc/malloc.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

// ============================================================================
// macOS P-Core QoS, Live Wired-RAM Detection & Apple Accelerate (AMX) Helpers
// ============================================================================

#import <unistd.h>
#import <dispatch/dispatch.h>
#import <stdatomic.h>

// Return accurate live reclaimable RAM bytes on macOS using true 16KB hardware page size
// (`sysconf(_SC_PAGESIZE)` = 16384 on Apple Silicon!).
// Counts `free + purgeable + max(speculative + inactive/2, external_page_count)` so clean
// reclaimable file-backed cache is recognized without double-counting inactive file pages!
uint64_t mist_macos_process_footprint_bytes(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (uint64_t)info.phys_footprint;
    }
    return 0;
}

// Ask macOS malloc zones to return free/dirty pages to the OS right now. Without this,
// freed caches/transient buffers remain in allocator arenas and still count against
// phys_footprint, contributing to macOS jetsam termination on unified memory.
uint64_t mist_macos_release_free_memory(void) {
    malloc_zone_t *zone = malloc_default_zone();
    if (!zone) return 0;
    return (uint64_t)malloc_zone_pressure_relief(zone, 0);
}

uint64_t mist_macos_available_bytes(void) {
    long ps = sysconf(_SC_PAGESIZE);
    uint64_t page_size = (ps > 0) ? (uint64_t)ps : 16384ULL;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        uint64_t inactive_plus_spec = ((uint64_t)vm.inactive_count >> 1) + (uint64_t)vm.speculative_count;
        uint64_t clean_file = (uint64_t)vm.external_page_count;
        uint64_t reclaimable = inactive_plus_spec > clean_file ? inactive_plus_spec : clean_file;
        uint64_t avail_pages = (uint64_t)vm.free_count
                             + (uint64_t)vm.purgeable_count
                             + reclaimable;
        return avail_pages * page_size;
    }
    return 0;
}

// Return Metal's `recommendedMaxWorkingSetSize` (e.g., ~51.84 GiB on 64 GiB M1 Max), or 0 if unavailable.
uint64_t mist_metal_recommended_working_set_bytes(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        return (uint64_t)[dev recommendedMaxWorkingSetSize];
    }
}

// Return Apple Silicon GPU core count from IOKit (`IOAccelerator` -> `gpu-core-count`), or 0 if unavailable
// (for example on virtualized CI runners or restricted sandboxes).
uint32_t mist_macos_gpu_core_count(void) {
    CFMutableDictionaryRef matching = IOServiceMatching("IOAccelerator");
    if (!matching) return 0;
    io_iterator_t iter = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter);
    if (kr != KERN_SUCCESS || iter == IO_OBJECT_NULL) return 0;

    uint32_t cores = 0;
    io_registry_entry_t service = IO_OBJECT_NULL;
    while ((service = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        CFTypeRef prop = IORegistryEntryCreateCFProperty(
            service,
            CFSTR("gpu-core-count"),
            kCFAllocatorDefault,
            0
        );
        if (!prop) {
            prop = IORegistryEntrySearchCFProperty(
                service,
                kIOServicePlane,
                CFSTR("gpu-core-count"),
                kCFAllocatorDefault,
                kIORegistryIterateRecursively | kIORegistryIterateParents
            );
        }
        IOObjectRelease(service);
        if (prop) {
            if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                int32_t val = 0;
                if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt32Type, &val) && val > 0) {
                    cores = (uint32_t)val;
                }
            } else if (CFGetTypeID(prop) == CFDataGetTypeID()) {
                CFIndex len = CFDataGetLength((CFDataRef)prop);
                if (len >= (CFIndex)sizeof(uint32_t)) {
                    uint32_t val = 0;
                    CFDataGetBytes((CFDataRef)prop, CFRangeMake(0, sizeof(uint32_t)), (UInt8 *)&val);
                    if (val > 0 && val < 4096) {
                        cores = val;
                    }
                }
            }
            CFRelease(prop);
            if (cores > 0) break;
        }
    }
    IOObjectRelease(iter);
    return cores;
}

// Live macOS GCD memory-pressure monitor (`0 = NORMAL`, `1 = WARN`, `2 = CRITICAL`).
static _Atomic uint32_t g_mem_pressure_level = 0;

static void mist_ensure_mem_pressure_monitor(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        dispatch_source_t src = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
            0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            q
        );
        if (src) {
            dispatch_source_set_event_handler(src, ^{
                unsigned long flags = dispatch_source_get_data(src);
                if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) {
                    atomic_store_explicit(&g_mem_pressure_level, 2u, memory_order_relaxed);
                } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) {
                    atomic_store_explicit(&g_mem_pressure_level, 1u, memory_order_relaxed);
                } else if (flags & DISPATCH_MEMORYPRESSURE_NORMAL) {
                    atomic_store_explicit(&g_mem_pressure_level, 0u, memory_order_relaxed);
                }
            });
            dispatch_resume(src);
        }
    });
}

uint32_t mist_macos_memory_pressure_level(void) {
    mist_ensure_mem_pressure_monitor();
    return atomic_load_explicit(&g_mem_pressure_level, memory_order_relaxed);
}

int mist_set_user_interactive_qos(void) {
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

int mist_perf_core_count(void) {
    int n = 0;
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &sz, NULL, 0) == 0 && n > 0) {
        return n;
    }
    return 0;
}

// Query total and available bytes on the volume containing `path`. Returns 0 on success.
int mist_macos_volume_space(const char *path, uint64_t *total_out, uint64_t *avail_out) {
    if (!path || !total_out || !avail_out) return -1;
    struct statvfs st;
    if (statvfs(path, &st) != 0) return -1;
    uint64_t fr = (uint64_t)(st.f_frsize ? st.f_frsize : st.f_bsize);
    *total_out = (uint64_t)st.f_blocks * fr;
    *avail_out = (uint64_t)st.f_bavail * fr;
    return 0;
}

// C[M, N] = A[M, K] * B[N, K]^T (row-major, AMX accelerated)
void mist_amx_sgemm_nt(int M, int N, int K, const float *A, const float *B, float *C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, K, B, K, 0.0f, C, N);
}

// C[M, N] = A[M, K] * B[K, N] (row-major, AMX accelerated)
void mist_amx_sgemm_nn(int M, int N, int K, const float *A, const float *B, float *C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
}

// ============================================================================
// Native macOS ImageIO Decoder (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF, ICO)
// Outputs tightly packed sRGB 8-bit RGB bytes (composited over white if alpha).
// ============================================================================
int mist_decode_image_rgb(const uint8_t *data, size_t len,
                          uint32_t *out_w, uint32_t *out_h, uint8_t **out_rgb) {
    if (!data || len == 0 || !out_w || !out_h || !out_rgb) return -1;
    *out_w = 0;
    *out_h = 0;
    *out_rgb = NULL;

    @autoreleasepool {
        CFDataRef cf_data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cf_data) return -2;
        CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, NULL);
        CFRelease(cf_data);
        if (!src) return -3;

        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return -4;

        size_t w = CGImageGetWidth(img);
        size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 65536 || h > 65536) {
            CGImageRelease(img);
            return -5;
        }

        size_t rgba_bytes = w * h * 4;
        uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
        if (!rgba) {
            CGImageRelease(img);
            return -6;
        }
        // Fill with opaque white so transparent PNG/WebP images composite cleanly on white.
        memset(rgba, 0xFF, rgba_bytes);

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGBitmapInfo bi = (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big;
        CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, bi);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            CGImageRelease(img);
            return -7;
        }

        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        uint8_t *rgb = (uint8_t *)malloc(w * h * 3);
        if (!rgb) {
            free(rgba);
            return -8;
        }
        size_t npix = w * h;
        for (size_t i = 0; i < npix; i++) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        free(rgba);

        *out_w = (uint32_t)w;
        *out_h = (uint32_t)h;
        *out_rgb = rgb;
        return 0;
    }
}

void mist_free_bytes(uint8_t *ptr) {
    if (ptr) free(ptr);
}

// ============================================================================
// macOS Keychain Helper for Encrypted HiState v3 Prefix Cache Keys
// ============================================================================
int mist_macos_keychain_get_or_create_key(const char *service,
                                          const char *account,
                                          int create_if_missing,
                                          uint8_t out_key[32],
                                          int32_t *out_os_status) {
    if (!service || !account || !out_key) {
        if (out_os_status) *out_os_status = (int32_t)errSecParam;
        return -1;
    }
    if (out_os_status) *out_os_status = 0;

    @autoreleasepool {
        NSString *ns_service = [NSString stringWithUTF8String:service];
        NSString *ns_account = [NSString stringWithUTF8String:account];
        if (!ns_service || !ns_account) {
            if (out_os_status) *out_os_status = (int32_t)errSecParam;
            return -1;
        }

        NSDictionary *query = @{
            (__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
            (__bridge id)kSecAttrService: ns_service,
            (__bridge id)kSecAttrAccount: ns_account,
            (__bridge id)kSecReturnData: @YES,
            (__bridge id)kSecMatchLimit: (__bridge id)kSecMatchLimitOne,
        };

        CFTypeRef result = NULL;
        OSStatus st = SecItemCopyMatching((__bridge CFDictionaryRef)query, &result);
        if (st == errSecSuccess && result != NULL) {
            NSData *data = (__bridge_transfer NSData *)result;
            if ([data length] != 32) {
                if (out_os_status) *out_os_status = (int32_t)errSecDecode;
                return -2;
            }
            memcpy(out_key, [data bytes], 32);
            return 0;
        }
        if (result != NULL) {
            CFRelease(result);
        }

        if (st != errSecItemNotFound || !create_if_missing) {
            if (out_os_status) *out_os_status = (int32_t)st;
            return -3;
        }

        uint8_t generated[32];
        int rng_st = SecRandomCopyBytes(kSecRandomDefault, sizeof(generated), generated);
        if (rng_st != errSecSuccess) {
            memset_s(generated, sizeof(generated), 0, sizeof(generated));
            if (out_os_status) *out_os_status = (int32_t)rng_st;
            return -4;
        }

        NSData *secret = [NSData dataWithBytes:generated length:sizeof(generated)];
        NSDictionary *add_query = @{
            (__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
            (__bridge id)kSecAttrService: ns_service,
            (__bridge id)kSecAttrAccount: ns_account,
            (__bridge id)kSecAttrAccessible: (__bridge id)kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            (__bridge id)kSecValueData: secret,
        };

        OSStatus add_st = SecItemAdd((__bridge CFDictionaryRef)add_query, NULL);
        if (add_st == errSecSuccess) {
            memcpy(out_key, generated, sizeof(generated));
            memset_s(generated, sizeof(generated), 0, sizeof(generated));
            return 0;
        }
        memset_s(generated, sizeof(generated), 0, sizeof(generated));

        if (add_st == errSecDuplicateItem) {
            // Concurrent startup race: another mist instance created the item first.
            CFTypeRef retry_res = NULL;
            OSStatus retry_st = SecItemCopyMatching((__bridge CFDictionaryRef)query, &retry_res);
            if (retry_st == errSecSuccess && retry_res != NULL) {
                NSData *data = (__bridge_transfer NSData *)retry_res;
                if ([data length] == 32) {
                    memcpy(out_key, [data bytes], 32);
                    return 0;
                }
            }
            if (retry_res != NULL) {
                CFRelease(retry_res);
            }
            if (out_os_status) *out_os_status = (int32_t)retry_st;
            return -5;
        }

        if (out_os_status) *out_os_status = (int32_t)add_st;
        return -5;
    }
}

// ============================================================================
// Direct Metal 3 GPU Backend (Zero-Copy UMA StorageModeShared, Batched CBs)
// Strict IEEE-754 lossless math (`fastMathEnabled = NO`).
// ============================================================================
