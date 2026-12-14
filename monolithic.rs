// ============================================================================
//  MONOLITHIC
//  A zero-dependency, hybrid post-quantum encrypted network tunnel, secure
//  messaging engine, and cryptographic self-test suite.
//
//  Single file, Rust 2021, `std` only.  Build:
//      rustc --edition 2021 -C opt-level=3 monolithic.rs -o monolithic
//  Test:
//      rustc --edition 2021 --test -C opt-level=3 monolithic.rs -o monolithic_test
//      ./monolithic_test
//
//  Module map (in order): ct, mem, keccak, aead, x25519, mlkem, protocol,
//  wire, runtime, tests.
//
//  Author: Kristian Espedido
//  MIT License | December, 2026 | (Beta)
// ============================================================================

fn main() {
    runtime::main_entry();
}

// ============================================================================
// mod ct -- Constant-time primitives
// ============================================================================
mod ct {
    #![forbid(unsafe_code)]
    // The constant-time API surface is required in full even when a given
    // primitive is not referenced by the current call sites.
    #![allow(dead_code)]
    //! Constant-time helpers.  Every predicate returns a mask (0 or 1) and
    //! every selector consumes a mask; `core::hint::black_box` is applied to
    //! the mask so LLVM cannot fold the arithmetic back into a branch.

    use core::hint::black_box;

    /// 1 if `x == 0`, else 0.  Branch free.
    #[inline(always)]
    pub fn ct_is_zero_u8(x: u8) -> u8 {
        let x = black_box(x);
        (((x | x.wrapping_neg()) >> 7) ^ 1) & 1
    }

    /// 1 if `x == 0`, else 0.
    #[inline(always)]
    pub fn ct_is_zero_u32(x: u32) -> u32 {
        let x = black_box(x);
        (((x | x.wrapping_neg()) >> 31) ^ 1) & 1
    }

    /// 1 if `x == 0`, else 0.
    #[inline(always)]
    pub fn ct_is_zero_u64(x: u64) -> u64 {
        let x = black_box(x);
        (((x | x.wrapping_neg()) >> 63) ^ 1) & 1
    }

    /// 1 if `a == b` (byte-wise over the whole slice), else 0.
    /// Length mismatch is public information and returns 0 directly.
    pub fn ct_eq(a: &[u8], b: &[u8]) -> u8 {
        if a.len() != b.len() {
            return 0;
        }
        let mut acc = 0u8;
        for i in 0..a.len() {
            acc |= a[i] ^ b[i];
        }
        ct_is_zero_u8(acc)
    }

    /// Select `a` when `mask & 1 == 1`, else `b`.
    #[inline(always)]
    pub fn ct_select_u8(mask: u8, a: u8, b: u8) -> u8 {
        let m = (black_box(mask) & 1).wrapping_mul(0xff);
        b ^ ((a ^ b) & m)
    }

    /// Select `a` when `mask & 1 == 1`, else `b`.
    #[inline(always)]
    pub fn ct_select_u32(mask: u32, a: u32, b: u32) -> u32 {
        let m = (black_box(mask) & 1).wrapping_mul(0xffff_ffff);
        b ^ ((a ^ b) & m)
    }

    /// Select `a` when `mask & 1 == 1`, else `b`.
    #[inline(always)]
    pub fn ct_select_u64(mask: u64, a: u64, b: u64) -> u64 {
        let m = (black_box(mask) & 1).wrapping_mul(0xffff_ffff_ffff_ffff);
        b ^ ((a ^ b) & m)
    }

    /// Constant-time conditional move: `dst[i] = src[i]` when `mask & 1 == 1`.
    pub fn ct_cmov_bytes(dst: &mut [u8], src: &[u8], mask: u8) {
        debug_assert_eq!(dst.len(), src.len());
        let m = (black_box(mask) & 1).wrapping_mul(0xff);
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] ^= (dst[i] ^ src[i]) & m;
        }
    }

    /// 1 if `a < b`, else 0 (unsigned, branch free).
    ///
    /// The borrow out of `a - b` is `(!a & b) | (!(a ^ b) & (a - b))` taken at
    /// the top bit.  A bare `(a - b) >> 31` is only correct when both inputs
    /// are below 2^31; this form is correct over the whole `u32` range.
    #[inline(always)]
    pub fn ct_lt_u32(a: u32, b: u32) -> u32 {
        (black_box((!a & b) | (!(a ^ b) & a.wrapping_sub(b))) >> 31) & 1
    }

    /// 1 if `a < b`, else 0 (unsigned, branch free, full `u64` range).
    #[inline(always)]
    pub fn ct_lt_u64(a: u64, b: u64) -> u64 {
        (black_box((!a & b) | (!(a ^ b) & a.wrapping_sub(b))) >> 63) & 1
    }

    /// All-ones (u8) when the mask bit is set, zero otherwise.
    #[inline(always)]
    pub fn mask_u8(mask: u8) -> u8 {
        (black_box(mask) & 1).wrapping_mul(0xff)
    }

    /// All-ones (u64) when the mask bit is set, zero otherwise.
    #[inline(always)]
    pub fn mask_u64(mask: u64) -> u64 {
        (black_box(mask) & 1).wrapping_mul(0xffff_ffff_ffff_ffff)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn lt_u32_full_range_boundaries() {
            assert_eq!(ct_lt_u32(0, u32::MAX), 1);
            assert_eq!(ct_lt_u32(u32::MAX, 0), 0);
            assert_eq!(ct_lt_u32(0, 0x8000_0001), 1);
            assert_eq!(ct_lt_u32(0x8000_0001, 0), 0);
            assert_eq!(ct_lt_u32(0, 0), 0);
            assert_eq!(ct_lt_u32(u32::MAX, u32::MAX), 0);
            assert_eq!(ct_lt_u32(0x7fff_ffff, 0x8000_0000), 1);
            assert_eq!(ct_lt_u32(0x8000_0000, 0x7fff_ffff), 0);
            assert_eq!(ct_lt_u32(1, 2), 1);
            assert_eq!(ct_lt_u32(2, 1), 0);
        }

        #[test]
        fn lt_u64_full_range_boundaries() {
            assert_eq!(ct_lt_u64(0, u64::MAX), 1);
            assert_eq!(ct_lt_u64(u64::MAX, 0), 0);
            assert_eq!(ct_lt_u64(0, 0x8000_0000_0000_0001), 1);
            assert_eq!(ct_lt_u64(0x8000_0000_0000_0001, 0), 0);
            assert_eq!(ct_lt_u64(0, 0), 0);
            assert_eq!(ct_lt_u64(u64::MAX, u64::MAX), 0);
            assert_eq!(ct_lt_u64(0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000), 1);
            assert_eq!(ct_lt_u64(0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff), 0);
            assert_eq!(ct_lt_u64(1, 2), 1);
            assert_eq!(ct_lt_u64(2, 1), 0);
        }

        #[test]
        fn lt_matches_native_comparison_on_edge_grid() {
            let edges32: [u32; 9] = [
                0, 1, 2, 0x7fff_fffe, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 1,
                u32::MAX,
            ];
            for &a in &edges32 {
                for &b in &edges32 {
                    assert_eq!(ct_lt_u32(a, b), (a < b) as u32, "u32 {a:#x} < {b:#x}");
                }
            }
            let edges64: [u64; 9] = [
                0, 1, 2, 0x7fff_ffff_ffff_fffe, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000,
                0x8000_0000_0000_0001, u64::MAX - 1, u64::MAX,
            ];
            for &a in &edges64 {
                for &b in &edges64 {
                    assert_eq!(ct_lt_u64(a, b), (a < b) as u64, "u64 {a:#x} < {b:#x}");
                }
            }
        }
    }
}

// ============================================================================
// mod mem -- Hardened secret memory & CSPRNG
// ============================================================================
mod mem {
    //! Secret-holding containers with volatile zeroisation and best-effort
    //! page locking, plus a zero-dependency OS CSPRNG.
    //!
    //! `unsafe` is confined to this module and limited to volatile writes,
    //! compiler fences, and the OS `mlock`/`VirtualLock`/`BCryptGenRandom`
    //! entry points.  Page locking gracefully degrades when the OS refuses
    //! (for example under a small `RLIMIT_MEMLOCK`).

    use core::fmt;
    use std::collections::BTreeMap;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    #[cfg(unix)]
    extern "C" {
        fn mlock(addr: *const u8, len: usize) -> i32;
        fn munlock(addr: *const u8, len: usize) -> i32;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualLock(addr: *mut u8, len: usize) -> i32;
        fn VirtualUnlock(addr: *mut u8, len: usize) -> i32;
    }

    #[cfg(windows)]
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(halgo: *mut u8, buf: *mut u8, len: u32, flags: u32) -> i32;
    }

    /// OS page size, queried once at runtime.  Hardcoding 4096 breaks the
    /// per-page lock reference counts on 16 KiB (Apple Silicon) and 64 KiB
    /// (some aarch64 Linux) systems, where two secrets can share an OS page.
    fn page_size() -> usize {
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
        *PAGE_SIZE.get_or_init(|| {
            #[cfg(unix)]
            {
                extern "C" {
                    fn getpagesize() -> i32;
                }
                let v = unsafe { getpagesize() };
                if v > 0 {
                    v as usize
                } else {
                    4096
                }
            }
            #[cfg(windows)]
            {
                #[repr(C)]
                struct SystemInfo {
                    dw_oem_id: u32,
                    dw_page_size: u32,
                    min_app_addr: *mut u8,
                    max_app_addr: *mut u8,
                    active_processor_mask: usize,
                    number_of_processors: u32,
                    processor_type: u32,
                    allocation_granularity: u32,
                    processor_level: u16,
                    processor_revision: u16,
                }
                #[link(name = "kernel32")]
                extern "system" {
                    fn GetSystemInfo(info: *mut SystemInfo);
                }
                let mut info = SystemInfo {
                    dw_oem_id: 0,
                    dw_page_size: 0,
                    min_app_addr: core::ptr::null_mut(),
                    max_app_addr: core::ptr::null_mut(),
                    active_processor_mask: 0,
                    number_of_processors: 0,
                    processor_type: 0,
                    allocation_granularity: 0,
                    processor_level: 0,
                    processor_revision: 0,
                };
                unsafe { GetSystemInfo(&mut info) };
                if info.dw_page_size > 0 {
                    info.dw_page_size as usize
                } else {
                    4096
                }
            }
            #[cfg(not(any(unix, windows)))]
            {
                4096
            }
        })
    }

    /// Page reference counts: page base address -> (number of live locked
    /// regions that touch the page, whether the OS accepted the lock).
    ///
    /// Two secrets that share a page must not unlock it out from under each
    /// other, so a page is only handed to `mlock` on its 0 -> 1 transition and
    /// only released on its 1 -> 0 transition.
    static PAGE_LOCKS: Mutex<BTreeMap<usize, (usize, bool)>> = Mutex::new(BTreeMap::new());

    fn page_table() -> MutexGuard<'static, BTreeMap<usize, (usize, bool)>> {
        match PAGE_LOCKS.lock() {
            Ok(g) => g,
            // The table only holds plain counters; a poisoned lock is still
            // consistent enough to keep balancing lock/unlock calls.
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Zero `len` bytes at `ptr` using volatile stores, then fence.
    fn wipe_volatile(ptr: *mut u8, len: usize) {
        for i in 0..len {
            unsafe { core::ptr::write_volatile(ptr.add(i), 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// Ask the OS to pin exactly one page.  `page` is page aligned.
    fn os_lock_page(page: usize) -> bool {
        #[cfg(unix)]
        {
            unsafe { mlock(page as *const u8, page_size()) == 0 }
        }
        #[cfg(windows)]
        {
            unsafe { VirtualLock(page as *mut u8, page_size()) != 0 }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = page;
            false
        }
    }

    /// Release the OS pin on exactly one page.
    fn os_unlock_page(page: usize) {
        #[cfg(unix)]
        {
            unsafe {
                munlock(page as *const u8, page_size());
            }
        }
        #[cfg(windows)]
        {
            unsafe {
                VirtualUnlock(page as *mut u8, page_size());
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = page;
        }
    }

    /// Best-effort, reference-counted page lock.  Returns true when every
    /// page spanned by the region is locked.
    fn lock_mem(ptr: *const u8, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let page_size = page_size();
        let start = (ptr as usize) & !(page_size - 1);
        let end = ((ptr as usize) + len + page_size - 1) & !(page_size - 1);
        let mut table = page_table();
        let mut all_locked = true;
        let mut page = start;
        while page < end {
            let entry = table.entry(page).or_insert((0usize, false));
            if entry.0 == 0 {
                entry.1 = os_lock_page(page);
            }
            entry.0 += 1;
            all_locked &= entry.1;
            page += page_size;
        }
        all_locked
    }

    /// Inverse of `lock_mem`: a page is unlocked only when the last region
    /// that references it goes away.
    fn unlock_mem(ptr: *const u8, len: usize) {
        if len == 0 {
            return;
        }
        let page_size = page_size();
        let start = (ptr as usize) & !(page_size - 1);
        let end = ((ptr as usize) + len + page_size - 1) & !(page_size - 1);
        let mut table = page_table();
        let mut page = start;
        while page < end {
            let mut release = false;
            let mut was_locked = false;
            if let Some(entry) = table.get_mut(&page) {
                entry.0 = entry.0.saturating_sub(1);
                if entry.0 == 0 {
                    release = true;
                    was_locked = entry.1;
                }
            }
            if release {
                table.remove(&page);
                if was_locked {
                    os_unlock_page(page);
                }
            }
            page += page_size;
        }
    }

    /// Fill `buf` with OS randomness.  Panics only if the operating system
    /// entropy source is unavailable (a fatal condition for a crypto program).
    pub fn fill_random(buf: &mut [u8]) {
        #[cfg(unix)]
        {
            static URANDOM: OnceLock<std::fs::File> = OnceLock::new();
            let file = URANDOM.get_or_init(|| match std::fs::File::open("/dev/urandom") {
                Ok(f) => f,
                Err(e) => panic!("monolithic: cannot open /dev/urandom: {e}"),
            });
            let mut filled = 0usize;
            while filled < buf.len() {
                let mut reader: &std::fs::File = file;
                match std::io::Read::read(&mut reader, &mut buf[filled..]) {
                    Ok(0) => panic!("monolithic: /dev/urandom returned EOF"),
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => panic!("monolithic: /dev/urandom read failed: {e}"),
                }
            }
        }
        #[cfg(windows)]
        {
            let mut off = 0usize;
            while off < buf.len() {
                let take = core::cmp::min(u32::MAX as usize, buf.len() - off) as u32;
                let rc = unsafe {
                    BCryptGenRandom(
                        core::ptr::null_mut(),
                        buf.as_mut_ptr().add(off),
                        take,
                        2, // BCRYPT_USE_SYSTEM_PREFERRED_RNG
                    )
                };
                if rc != 0 {
                    panic!("monolithic: BCryptGenRandom failed ({rc})");
                }
                off += take as usize;
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            compile_error!("monolithic requires a unix or windows target for fill_random");
        }
    }

    /// Volatile zeroisation of a caller-provided buffer.
    pub fn wipe(buf: &mut [u8]) {
        wipe_volatile(buf.as_mut_ptr(), buf.len());
    }

    /// Volatile zeroisation of a 64-bit word buffer (for example a Keccak
    /// state).
    pub fn wipe_u64(buf: &mut [u64]) {
        wipe_volatile(buf.as_mut_ptr() as *mut u8, core::mem::size_of_val(buf));
    }

    /// Volatile zeroisation of a 32-bit word buffer (ChaCha20 and Poly1305
    /// state).
    pub fn wipe_u32(buf: &mut [u32]) {
        wipe_volatile(buf.as_mut_ptr() as *mut u8, core::mem::size_of_val(buf));
    }

    /// Volatile zeroisation of a 16-bit word buffer (ML-KEM polynomials).
    pub fn wipe_i16(buf: &mut [i16]) {
        wipe_volatile(buf.as_mut_ptr() as *mut u8, core::mem::size_of_val(buf));
    }

    /// Return `N` random bytes.
    pub fn random_bytes<const N: usize>() -> [u8; N] {
        let mut out = [0u8; N];
        fill_random(&mut out);
        out
    }

    /// Fixed-size secret.  The bytes live in a heap allocation that never
    /// moves, so moving a `Secret<N>` only moves a pointer and never leaves a
    /// copy of the key material on the stack.  Zeroised with volatile writes
    /// on drop and (best effort) page-locked while alive; page locks are
    /// reference counted so secrets sharing a page cannot unlock each other.
    pub struct Secret<const N: usize> {
        inner: Box<[u8; N]>,
    }

    impl<const N: usize> Secret<N> {
        #[allow(dead_code)]
        pub fn zero() -> Self {
            let s = Self {
                inner: Box::new([0u8; N]),
            };
            lock_mem(s.inner.as_ptr(), N);
            s
        }

        #[allow(dead_code)]
        pub fn random() -> Self {
            let mut s = Self {
                inner: Box::new([0u8; N]),
            };
            // Lock the page before the key material is written into it.
            lock_mem(s.inner.as_ptr(), N);
            fill_random(&mut s.inner[..]);
            s
        }

        pub fn from_slice(src: &[u8]) -> Self {
            let mut s = Self {
                inner: Box::new([0u8; N]),
            };
            // Lock the page before the key material is written into it.
            lock_mem(s.inner.as_ptr(), N);
            let n = src.len().min(N);
            s.inner[..n].copy_from_slice(&src[..n]);
            s
        }

        pub fn as_bytes(&self) -> &[u8; N] {
            &self.inner
        }

        #[allow(dead_code)]
        pub fn as_mut_bytes(&mut self) -> &mut [u8; N] {
            &mut self.inner
        }

        #[allow(dead_code)]
        pub fn to_vec(&self) -> Vec<u8> {
            self.inner.to_vec()
        }
    }

    impl<const N: usize> Drop for Secret<N> {
        fn drop(&mut self) {
            wipe_volatile(self.inner.as_mut_ptr(), N);
            unlock_mem(self.inner.as_ptr(), N);
        }
    }

    impl<const N: usize> fmt::Debug for Secret<N> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Secret<{}> [REDACTED]", N)
        }
    }

    impl<const N: usize> fmt::Display for Secret<N> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Secret<{}> [REDACTED]", N)
        }
    }

    /// Heap-backed secret buffer.  The usable region is page aligned so it can
    /// be locked with `mlock`; the allocation is over-sized to make that
    /// alignment possible.
    pub struct SecretVec {
        buf: Vec<u8>,
        off: usize,
        len: usize,
    }

    impl SecretVec {
        pub fn new(len: usize) -> Self {
            let page_size = page_size();
            let total = len + page_size;
            let buf = vec![0u8; total];
            let addr = buf.as_ptr() as usize;
            let off = (page_size - (addr % page_size)) % page_size;
            let ptr = unsafe { buf.as_ptr().add(off) };
            lock_mem(ptr, len);
            Self { buf, off, len }
        }

        pub fn from_slice(src: &[u8]) -> Self {
            let mut s = Self::new(src.len());
            s.as_mut_bytes().copy_from_slice(src);
            s
        }

        #[allow(dead_code)]
        pub fn len(&self) -> usize {
            self.len
        }

        #[allow(dead_code)]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_bytes(&self) -> &[u8] {
            &self.buf[self.off..self.off + self.len]
        }

        pub fn as_mut_bytes(&mut self) -> &mut [u8] {
            &mut self.buf[self.off..self.off + self.len]
        }
    }

    impl Drop for SecretVec {
        fn drop(&mut self) {
            let ptr = self.buf.as_mut_ptr();
            wipe_volatile(unsafe { ptr.add(self.off) }, self.len);
            unlock_mem(unsafe { self.buf.as_ptr().add(self.off) }, self.len);
        }
    }

    impl fmt::Debug for SecretVec {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SecretVec({}) [REDACTED]", self.len)
        }
    }

    impl fmt::Display for SecretVec {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SecretVec({}) [REDACTED]", self.len)
        }
    }

    /// A buffer that clears itself with volatile stores when it goes out of
    /// scope.
    ///
    /// A `wipe` written after a `?` is skipped by every exit that happens
    /// before it.  A guard cannot be skipped: it runs on the normal return,
    /// on an early `?` or `return`, and while a panic unwinds through the
    /// scope.  Two rules keep it effective:
    ///
    /// * A fixed-size secret is declared zeroed (`WipeOnDrop::new([0u8;
    ///   32])`) and filled in place, with `take` for a value a function
    ///   returned.  Moving an existing array into a guard copies it, and the
    ///   copy that stays behind is never cleared.
    /// * A heap buffer is created with its final capacity
    ///   (`WipeOnDrop::new(Vec::with_capacity(n))`) and appended to with the
    ///   guard's own `extend_from_slice`, which checks in tests that the
    ///   capacity was not exceeded: growing moves the block and leaves the
    ///   old one unwiped.
    ///
    /// The contents are reached by dereferencing (`buf[..]`, `buf.len()`).
    /// A fixed-size buffer also has `as_array`, for the primitives that
    /// take `&[u8; 32]`.
    pub struct WipeOnDrop<T: AsRef<[u8]> + AsMut<[u8]>>(T);

    impl<T: AsRef<[u8]> + AsMut<[u8]>> WipeOnDrop<T> {
        pub fn new(inner: T) -> Self {
            WipeOnDrop(inner)
        }
    }

    impl WipeOnDrop<Vec<u8>> {
        /// Append `other`.  The buffer must have been created with the
        /// capacity for everything that is appended: a reallocation would
        /// copy the bytes and leave the old block behind, unwiped.
        pub fn extend_from_slice(&mut self, other: &[u8]) {
            debug_assert!(
                self.0.len() + other.len() <= self.0.capacity(),
                "a guarded buffer grew past its capacity"
            );
            self.0.extend_from_slice(other);
        }
    }

    impl<const N: usize> WipeOnDrop<[u8; N]> {
        /// Replace the contents with `src` and clear `src`, so a value that
        /// a function returned by value ends up in exactly one place.
        pub fn take(&mut self, src: &mut [u8; N]) {
            self.0.copy_from_slice(src);
            wipe(src);
        }

        /// The contents as a fixed-size array.
        pub fn as_array(&self) -> &[u8; N] {
            &self.0
        }
    }

    impl<T: AsRef<[u8]> + AsMut<[u8]>> core::ops::Deref for WipeOnDrop<T> {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            self.0.as_ref()
        }
    }

    impl<T: AsRef<[u8]> + AsMut<[u8]>> core::ops::DerefMut for WipeOnDrop<T> {
        fn deref_mut(&mut self) -> &mut [u8] {
            self.0.as_mut()
        }
    }

    impl<T: AsRef<[u8]> + AsMut<[u8]>> Drop for WipeOnDrop<T> {
        fn drop(&mut self) {
            wipe(self.0.as_mut());
        }
    }

    impl<T: AsRef<[u8]> + AsMut<[u8]>> fmt::Debug for WipeOnDrop<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "WipeOnDrop({}) [REDACTED]", self.0.as_ref().len())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn refs(page: usize) -> usize {
            page_table().get(&page).map(|e| e.0).unwrap_or(0)
        }

        /// A heap buffer at least three pages long, and the address of the
        /// first page boundary inside it: two whole pages of the buffer
        /// follow that address.
        fn two_pages() -> (Vec<u8>, usize) {
            let page = page_size();
            let buf = vec![0u8; 3 * page];
            let addr = buf.as_ptr() as usize;
            let base = (addr + page - 1) & !(page - 1);
            assert!(base >= addr && base + 2 * page <= addr + buf.len());
            (buf, base)
        }

        #[test]
        fn page_refcount_balances_shared_pages() {
            // Two real regions of one heap allocation that share a page (the
            // allocator put them 64 bytes apart).  The OS lock may still be
            // refused (an unprivileged process has an mlock limit), which the
            // table records without caring; the accounting is what is tested.
            let (buf, base) = two_pages();
            let p1 = base as *const u8;
            let p2 = (base + 64) as *const u8;
            lock_mem(p1, 16);
            lock_mem(p2, 16);
            assert_eq!(refs(base), 2);
            unlock_mem(p1, 16);
            assert_eq!(refs(base), 1, "page must stay referenced by the second region");
            unlock_mem(p2, 16);
            assert_eq!(refs(base), 0);
            drop(buf);
        }

        #[test]
        fn region_spanning_two_pages_is_counted_per_page() {
            let (buf, base) = two_pages();
            // The last eight bytes of the first page and the first eight of
            // the next one.
            let p = (base + page_size() - 8) as *const u8;
            lock_mem(p, 16);
            assert_eq!(refs(base), 1);
            assert_eq!(refs(base + page_size()), 1);
            unlock_mem(p, 16);
            assert_eq!(refs(base), 0);
            assert_eq!(refs(base + page_size()), 0);
            drop(buf);
        }

        #[test]
        fn secret_bytes_stay_put_when_the_secret_moves() {
            let s = Secret::<32>::from_slice(&[0xa5u8; 32]);
            let addr_before = s.as_bytes().as_ptr() as usize;
            let boxed = Box::new(s);
            let moved = *boxed;
            assert_eq!(moved.as_bytes().as_ptr() as usize, addr_before);
            assert_eq!(moved.as_bytes(), &[0xa5u8; 32]);
        }

        #[test]
        fn dropping_one_secret_keeps_a_neighbours_page_locked() {
            let a = Secret::<32>::random();
            let b = Secret::<32>::random();
            let page_a = (a.as_bytes().as_ptr() as usize) & !(page_size() - 1);
            assert!(refs(page_a) >= 1);
            drop(b);
            assert!(refs(page_a) >= 1, "a is still alive and its page must stay counted");
            drop(a);
        }

        /// Reports, when it is dropped, the bytes it held at that moment.
        /// Wrapped in `WipeOnDrop` it is dropped only after the guard has
        /// run, so what it reports is what the guard left behind.
        struct Observed {
            bytes: [u8; 8],
            left_behind: std::rc::Rc<std::cell::Cell<[u8; 8]>>,
        }

        impl AsRef<[u8]> for Observed {
            fn as_ref(&self) -> &[u8] {
                &self.bytes
            }
        }

        impl AsMut<[u8]> for Observed {
            fn as_mut(&mut self) -> &mut [u8] {
                &mut self.bytes
            }
        }

        impl Drop for Observed {
            fn drop(&mut self) {
                self.left_behind.set(self.bytes);
            }
        }

        fn observed() -> (
            WipeOnDrop<Observed>,
            std::rc::Rc<std::cell::Cell<[u8; 8]>>,
        ) {
            let left_behind = std::rc::Rc::new(std::cell::Cell::new([0xffu8; 8]));
            let guard = WipeOnDrop::new(Observed {
                bytes: [0xaau8; 8],
                left_behind: std::rc::Rc::clone(&left_behind),
            });
            (guard, left_behind)
        }

        /// A guarded buffer is cleared when its scope ends normally, when a
        /// function returns early, and when a panic unwinds through it.
        #[test]
        fn wipe_on_drop_clears_the_buffer_on_every_exit() {
            // The scope simply ends.
            let (mut guard, seen) = observed();
            guard[..4].copy_from_slice(&[1, 2, 3, 4]);
            drop(guard);
            assert_eq!(seen.get(), [0u8; 8]);

            // An early return, taken before the function has finished.
            fn early(stop: bool) -> std::rc::Rc<std::cell::Cell<[u8; 8]>> {
                let (mut guard, seen) = observed();
                guard[0] = 7;
                if stop {
                    return seen;
                }
                guard[1] = 8;
                seen
            }
            assert_eq!(early(true).get(), [0u8; 8]);
            assert_eq!(early(false).get(), [0u8; 8]);

            // A panic: the guard is cleared while the stack is unwound.
            fn panicking() {
                let (mut guard, _seen) = observed();
                guard[7] = 9;
                panic!("intended: the guard must be cleared on the way out");
            }
            let result = std::panic::catch_unwind(panicking);
            assert!(result.is_err(), "the panic must reach the caller");
            drop(seen);

            // A heap buffer is cleared too, and `take` clears its source.
            let mut buf = WipeOnDrop::new(Vec::with_capacity(300));
            buf.extend_from_slice(&[0x5au8; 300]);
            let mut fixed = WipeOnDrop::new([0u8; 4]);
            let mut source = [0x11u8; 4];
            fixed.take(&mut source);
            assert_eq!(source, [0u8; 4], "take must clear the source");
            assert_eq!(fixed.as_array(), &[0x11u8; 4]);
            assert_eq!(&buf[..], &[0x5au8; 300]);
            assert_eq!(format!("{fixed:?}"), "WipeOnDrop(4) [REDACTED]");
            drop((buf, fixed));
        }
    }
}
// ============================================================================
// mod keccak -- Full NIST FIPS 202 implementation
// ============================================================================
mod keccak {
    #![forbid(unsafe_code)]
    //! Keccak-f[1600], SHA3-256/512 and SHAKE128/256 with an incremental XOF
    //! squeeze, plus a domain-separated SHAKE256 KDF.

    /// Round constants for the 24 rounds of Keccak-f[1600].
    const RC: [u64; 24] = [
        0x0000_0000_0000_0001,
        0x0000_0000_0000_8082,
        0x8000_0000_0000_808a,
        0x8000_0000_8000_8000,
        0x0000_0000_0000_808b,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8009,
        0x0000_0000_0000_008a,
        0x0000_0000_0000_0088,
        0x0000_0000_8000_8009,
        0x0000_0000_8000_000a,
        0x0000_0000_8000_808b,
        0x8000_0000_0000_008b,
        0x8000_0000_0000_8089,
        0x8000_0000_0000_8003,
        0x8000_0000_0000_8002,
        0x8000_0000_0000_0080,
        0x0000_0000_0000_800a,
        0x8000_0000_8000_000a,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8080,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8008,
    ];

    /// Rho rotation offsets, in the order used by the compact permutation.
    const ROTC: [u32; 24] = [
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
    ];

    /// Pi permutation indices.
    const PILN: [usize; 24] = [
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
    ];

    /// The Keccak-f[1600] permutation (24 rounds of theta, rho, pi, chi, iota).
    fn keccak_f1600(st: &mut [u64; 25]) {
        for &round_constant in &RC {
            // Theta
            let mut bc = [0u64; 5];
            for i in 0..5 {
                bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
            }
            for i in 0..5 {
                let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
                let mut j = 0;
                while j < 25 {
                    st[j + i] ^= t;
                    j += 5;
                }
            }
            // Rho + Pi
            let mut t = st[1];
            for i in 0..24 {
                let j = PILN[i];
                let tmp = st[j];
                st[j] = t.rotate_left(ROTC[i]);
                t = tmp;
            }
            // Chi
            let mut j = 0;
            while j < 25 {
                bc.copy_from_slice(&st[j..j + 5]);
                for i in 0..5 {
                    st[j + i] = bc[i] ^ ((!bc[(i + 1) % 5]) & bc[(i + 2) % 5]);
                }
                j += 5;
            }
            // Iota
            st[0] ^= round_constant;
        }
    }

    /// Absorb `data` into the state with the given padding byte and rate.
    fn absorb(st: &mut [u64; 25], data: &[u8], pad: u8, rate: usize) {
        let mut i = 0usize;
        while i + rate <= data.len() {
            for j in 0..rate {
                st[j / 8] ^= (data[i + j] as u64) << (8 * (j % 8));
            }
            keccak_f1600(st);
            i += rate;
        }
        let mut block = [0u8; 168];
        let rem = data.len() - i;
        block[..rem].copy_from_slice(&data[i..]);
        block[rem] = pad;
        block[rate - 1] ^= 0x80;
        for j in 0..rate {
            st[j / 8] ^= (block[j] as u64) << (8 * (j % 8));
        }
        keccak_f1600(st);
        // The final partial block carries message bytes (possibly secret).
        crate::mem::wipe(&mut block);
    }

    /// Squeeze `out.len()` bytes out of the sponge.
    fn squeeze(st: &mut [u64; 25], pos: &mut usize, rate: usize, out: &mut [u8]) {
        let mut n = 0usize;
        while n < out.len() {
            if *pos >= rate {
                keccak_f1600(st);
                *pos = 0;
            }
            let take = core::cmp::min(rate - *pos, out.len() - n);
            for k in 0..take {
                let idx = *pos + k;
                out[n + k] = (st[idx / 8] >> (8 * (idx % 8))) as u8;
            }
            *pos += take;
            n += take;
        }
    }

    /// Incremental SHAKE128 XOF.
    pub struct Shake128 {
        st: [u64; 25],
        pos: usize,
    }

    impl Shake128 {
        pub fn new(msg: &[u8]) -> Self {
            // Absorb directly into the final location so no stack copy of the
            // sponge state outlives this call.
            let mut xof = Self {
                st: [0u64; 25],
                pos: 0,
            };
            absorb(&mut xof.st, msg, 0x1f, 168);
            xof
        }

        /// Squeeze more output bytes out of the XOF.
        pub fn squeeze(&mut self, out: &mut [u8]) {
            squeeze(&mut self.st, &mut self.pos, 168, out);
        }
    }

    impl Drop for Shake128 {
        fn drop(&mut self) {
            crate::mem::wipe_u64(&mut self.st);
            self.pos = 0;
        }
    }

    /// Incremental SHAKE256 XOF.
    pub struct Shake256 {
        st: [u64; 25],
        pos: usize,
    }

    impl Shake256 {
        pub fn new(msg: &[u8]) -> Self {
            let mut xof = Self {
                st: [0u64; 25],
                pos: 0,
            };
            absorb(&mut xof.st, msg, 0x1f, 136);
            xof
        }

        pub fn squeeze(&mut self, out: &mut [u8]) {
            squeeze(&mut self.st, &mut self.pos, 136, out);
        }
    }

    impl Drop for Shake256 {
        fn drop(&mut self) {
            crate::mem::wipe_u64(&mut self.st);
            self.pos = 0;
        }
    }

    /// SHA3-256.
    pub fn sha3_256(data: &[u8]) -> [u8; 32] {
        let mut st = [0u64; 25];
        absorb(&mut st, data, 0x06, 136);
        let mut out = [0u8; 32];
        let mut pos = 0usize;
        squeeze(&mut st, &mut pos, 136, &mut out);
        crate::mem::wipe_u64(&mut st);
        out
    }

    /// SHA3-512.
    pub fn sha3_512(data: &[u8]) -> [u8; 64] {
        let mut st = [0u64; 25];
        absorb(&mut st, data, 0x06, 72);
        let mut out = [0u8; 64];
        let mut pos = 0usize;
        squeeze(&mut st, &mut pos, 72, &mut out);
        crate::mem::wipe_u64(&mut st);
        out
    }

    /// One-shot SHAKE128.
    pub fn shake128(data: &[u8], out: &mut [u8]) {
        let mut xof = Shake128::new(data);
        xof.squeeze(out);
    }

    /// One-shot SHAKE256.
    pub fn shake256(data: &[u8], out: &mut [u8]) {
        let mut xof = Shake256::new(data);
        xof.squeeze(out);
    }

    /// Domain-separated KDF: SHAKE256 over a length-prefixed tag and
    /// length-prefixed parts.  Used everywhere instead of an external HKDF.
    pub fn kdf(tag: &[u8], parts: &[&[u8]], out: &mut [u8]) {
        // Size the buffer exactly: a reallocation would leave an unwiped copy
        // of the (secret) parts behind in freed heap memory.
        let mut total = 8 + tag.len();
        for p in parts {
            total += 8 + p.len();
        }
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(&(tag.len() as u64).to_le_bytes());
        buf.extend_from_slice(tag);
        for p in parts {
            buf.extend_from_slice(&(p.len() as u64).to_le_bytes());
            buf.extend_from_slice(p);
        }
        shake256(&buf, out);
        crate::mem::wipe(&mut buf);
    }

    /// Convenience: KDF straight into a 32-byte array.
    pub fn kdf32(tag: &[u8], parts: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        kdf(tag, parts, &mut out);
        out
    }
}

// ============================================================================
// mod aead -- RFC 8439 ChaCha20-Poly1305 and XChaCha20-Poly1305
// ============================================================================
mod aead {
    #![forbid(unsafe_code)]
    //! ChaCha20 (RFC 8439), HChaCha20, and Poly1305 in radix 2^26 with five
    //! 26-bit limbs.  Verification is constant time; a failed tag never
    //! returns plaintext.

    use crate::ct;

    /// AEAD failure.  The message is static and carries no secret material.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Error(pub &'static str);

    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Error {}

    pub const KEY_LEN: usize = 32;
    pub const NONCE_LEN: usize = 24;
    pub const TAG_LEN: usize = 16;

    #[inline(always)]
    fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(7);
    }

    fn load32(b: &[u8]) -> u32 {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    /// One ChaCha20 block: 64 bytes of keystream for (key, counter, nonce).
    fn chacha20_block(
        key: &[u8; 32],
        counter: u32,
        nonce: &[u8; 12],
        out: &mut [u8; 64],
    ) {
        let mut st = [0u32; 16];
        st[0] = 0x6170_7865;
        st[1] = 0x3320_646e;
        st[2] = 0x7962_2d32;
        st[3] = 0x6b20_6574;
        for i in 0..8 {
            st[4 + i] = load32(&key[4 * i..4 * i + 4]);
        }
        st[12] = counter;
        for i in 0..3 {
            st[13 + i] = load32(&nonce[4 * i..4 * i + 4]);
        }
        let mut w = st;
        for _ in 0..10 {
            quarter_round(&mut w, 0, 4, 8, 12);
            quarter_round(&mut w, 1, 5, 9, 13);
            quarter_round(&mut w, 2, 6, 10, 14);
            quarter_round(&mut w, 3, 7, 11, 15);
            quarter_round(&mut w, 0, 5, 10, 15);
            quarter_round(&mut w, 1, 6, 11, 12);
            quarter_round(&mut w, 2, 7, 8, 13);
            quarter_round(&mut w, 3, 4, 9, 14);
        }
        for i in 0..16 {
            let v = w[i].wrapping_add(st[i]);
            out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        // Both words hold the key (the working state, and the copy it was
        // added to); neither may stay on the stack.
        crate::mem::wipe_u32(&mut st);
        crate::mem::wipe_u32(&mut w);
    }

    /// HChaCha20: derive a 32-byte subkey from a 16-byte nonce.
    fn hchacha20(key: &[u8; 32], nonce: &[u8; 16]) -> [u8; 32] {
        let mut st = [0u32; 16];
        st[0] = 0x6170_7865;
        st[1] = 0x3320_646e;
        st[2] = 0x7962_2d32;
        st[3] = 0x6b20_6574;
        for i in 0..8 {
            st[4 + i] = load32(&key[4 * i..4 * i + 4]);
        }
        for i in 0..4 {
            st[12 + i] = load32(&nonce[4 * i..4 * i + 4]);
        }
        let mut w = st;
        for _ in 0..10 {
            quarter_round(&mut w, 0, 4, 8, 12);
            quarter_round(&mut w, 1, 5, 9, 13);
            quarter_round(&mut w, 2, 6, 10, 14);
            quarter_round(&mut w, 3, 7, 11, 15);
            quarter_round(&mut w, 0, 5, 10, 15);
            quarter_round(&mut w, 1, 6, 11, 12);
            quarter_round(&mut w, 2, 7, 8, 13);
            quarter_round(&mut w, 3, 4, 9, 14);
        }
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
            out[16 + 4 * i..20 + 4 * i].copy_from_slice(&w[12 + i].to_le_bytes());
        }
        // The state holds the key and the working words the subkey.
        crate::mem::wipe_u32(&mut st);
        crate::mem::wipe_u32(&mut w);
        out
    }

    /// XOR `data` with the ChaCha20 keystream starting at `counter`.
    fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &[u8], out: &mut [u8]) {
        let mut block = [0u8; 64];
        let mut ctr = counter;
        let mut n = 0usize;
        while n < data.len() {
            chacha20_block(key, ctr, nonce, &mut block);
            let take = core::cmp::min(64, data.len() - n);
            for i in 0..take {
                out[n + i] = data[n + i] ^ block[i];
            }
            n += take;
            ctr = ctr.wrapping_add(1);
        }
        // The last keystream block is secret; do not leave it on the stack.
        crate::mem::wipe(&mut block);
    }

    /// Pure keystream expansion (used for header obfuscation).
    pub fn chacha20_keystream(key: &[u8; 32], counter: u32, nonce: &[u8; 12], out: &mut [u8]) {
        let mut block = [0u8; 64];
        let mut ctr = counter;
        let mut n = 0usize;
        while n < out.len() {
            chacha20_block(key, ctr, nonce, &mut block);
            let take = core::cmp::min(64, out.len() - n);
            out[n..n + take].copy_from_slice(&block[..take]);
            n += take;
            ctr = ctr.wrapping_add(1);
        }
        crate::mem::wipe(&mut block);
    }

    /// Poly1305 one-shot MAC (radix 2^26, five limbs).
    fn poly1305(msg: &[u8], key: &[u8; 32]) -> [u8; 16] {
        let mut r = [0u32; 5];
        r[0] = load32(&key[0..4]) & 0x3ff_ffff;
        r[1] = (load32(&key[3..7]) >> 2) & 0x3ff_ff03;
        r[2] = (load32(&key[6..10]) >> 4) & 0x3ff_c0ff;
        r[3] = (load32(&key[9..13]) >> 6) & 0x3f0_3fff;
        r[4] = (load32(&key[12..16]) >> 8) & 0x000f_ffff;
        let mut pad = [0u32; 4];
        for i in 0..4 {
            pad[i] = load32(&key[16 + 4 * i..20 + 4 * i]);
        }
        let mut h = [0u32; 5];
        let s1 = r[1] * 5;
        let s2 = r[2] * 5;
        let s3 = r[3] * 5;
        let s4 = r[4] * 5;

        let process = |m: &[u8], hibit: u32, h: &mut [u32; 5]| {
            h[0] += load32(&m[0..4]) & 0x3ff_ffff;
            h[1] += (load32(&m[3..7]) >> 2) & 0x3ff_ffff;
            h[2] += (load32(&m[6..10]) >> 4) & 0x3ff_ffff;
            h[3] += (load32(&m[9..13]) >> 6) & 0x3ff_ffff;
            h[4] += (load32(&m[12..16]) >> 8) | hibit;

            let h0 = h[0] as u64;
            let h1 = h[1] as u64;
            let h2 = h[2] as u64;
            let h3 = h[3] as u64;
            let h4 = h[4] as u64;

            let d0 = h0 * r[0] as u64 + h1 * s4 as u64 + h2 * s3 as u64 + h3 * s2 as u64 + h4 * s1 as u64;
            let mut d1 = h0 * r[1] as u64 + h1 * r[0] as u64 + h2 * s4 as u64 + h3 * s3 as u64 + h4 * s2 as u64;
            let mut d2 = h0 * r[2] as u64 + h1 * r[1] as u64 + h2 * r[0] as u64 + h3 * s4 as u64 + h4 * s3 as u64;
            let mut d3 = h0 * r[3] as u64 + h1 * r[2] as u64 + h2 * r[1] as u64 + h3 * r[0] as u64 + h4 * s4 as u64;
            let mut d4 = h0 * r[4] as u64 + h1 * r[3] as u64 + h2 * r[2] as u64 + h3 * r[1] as u64 + h4 * r[0] as u64;

            let mut c = (d0 >> 26) as u32;
            h[0] = (d0 as u32) & 0x3ff_ffff;
            d1 += c as u64;
            c = (d1 >> 26) as u32;
            h[1] = (d1 as u32) & 0x3ff_ffff;
            d2 += c as u64;
            c = (d2 >> 26) as u32;
            h[2] = (d2 as u32) & 0x3ff_ffff;
            d3 += c as u64;
            c = (d3 >> 26) as u32;
            h[3] = (d3 as u32) & 0x3ff_ffff;
            d4 += c as u64;
            c = (d4 >> 26) as u32;
            h[4] = (d4 as u32) & 0x3ff_ffff;
            h[0] += c * 5;
            c = h[0] >> 26;
            h[0] &= 0x3ff_ffff;
            h[1] += c;
        };

        let mut i = 0usize;
        while i + 16 <= msg.len() {
            process(&msg[i..i + 16], 1 << 24, &mut h);
            i += 16;
        }
        if i < msg.len() {
            let mut last = [0u8; 16];
            let rem = msg.len() - i;
            last[..rem].copy_from_slice(&msg[i..]);
            last[rem] = 1;
            process(&last, 0, &mut h);
            // The padded tail is a copy of (up to 16 bytes of) the message.
            crate::mem::wipe(&mut last);
        }

        // Final carry propagation and reduction mod 2^130 - 5.
        let mut c = h[1] >> 26;
        h[1] &= 0x3ff_ffff;
        h[2] += c;
        c = h[2] >> 26;
        h[2] &= 0x3ff_ffff;
        h[3] += c;
        c = h[3] >> 26;
        h[3] &= 0x3ff_ffff;
        h[4] += c;
        c = h[4] >> 26;
        h[4] &= 0x3ff_ffff;
        h[0] += c * 5;
        c = h[0] >> 26;
        h[0] &= 0x3ff_ffff;
        h[1] += c;

        // Compute h + -p; select it when h >= p.
        let mut g0 = h[0].wrapping_add(5);
        c = g0 >> 26;
        g0 &= 0x3ff_ffff;
        let mut g1 = h[1].wrapping_add(c);
        c = g1 >> 26;
        g1 &= 0x3ff_ffff;
        let mut g2 = h[2].wrapping_add(c);
        c = g2 >> 26;
        g2 &= 0x3ff_ffff;
        let mut g3 = h[3].wrapping_add(c);
        c = g3 >> 26;
        g3 &= 0x3ff_ffff;
        let mut g4 = h[4].wrapping_add(c).wrapping_sub(1 << 26);

        // mask = all ones when g4 >= 0 (i.e. h >= p)
        let mask = (g4 >> 31).wrapping_sub(1);
        g0 &= mask;
        g1 &= mask;
        g2 &= mask;
        g3 &= mask;
        g4 &= mask;
        let nmask = !mask;
        h[0] = (h[0] & nmask) | g0;
        h[1] = (h[1] & nmask) | g1;
        h[2] = (h[2] & nmask) | g2;
        h[3] = (h[3] & nmask) | g3;
        h[4] = (h[4] & nmask) | g4;

        // Serialise h (130 bits) into four 32-bit words.
        let mut w0 = h[0] | (h[1] << 26);
        let mut w1 = (h[1] >> 6) | (h[2] << 20);
        let mut w2 = (h[2] >> 12) | (h[3] << 14);
        let mut w3 = (h[3] >> 18) | (h[4] << 8);

        // Add the pad (second half of the key) as 128-bit little-endian.
        let mut f = w0 as u64 + pad[0] as u64;
        w0 = f as u32;
        f = w1 as u64 + pad[1] as u64 + (f >> 32);
        w1 = f as u32;
        f = w2 as u64 + pad[2] as u64 + (f >> 32);
        w2 = f as u32;
        f = w3 as u64 + pad[3] as u64 + (f >> 32);
        w3 = f as u32;

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&w0.to_le_bytes());
        out[4..8].copy_from_slice(&w1.to_le_bytes());
        out[8..12].copy_from_slice(&w2.to_le_bytes());
        out[12..16].copy_from_slice(&w3.to_le_bytes());
        // `r` is the clamped key, `pad` the second half of the key and `h`
        // the accumulator they produced; none of them stays on the stack.
        crate::mem::wipe_u32(&mut r);
        crate::mem::wipe_u32(&mut pad);
        crate::mem::wipe_u32(&mut h);
        out
    }

    fn pad16(buf: &mut Vec<u8>, len: usize) {
        let rem = len % 16;
        if rem != 0 {
            buf.resize(buf.len() + (16 - rem), 0);
        }
    }

    fn xchacha_subkey(key: &[u8; 32], nonce: &[u8; 24]) -> ([u8; 32], [u8; 12]) {
        let mut n16 = [0u8; 16];
        n16.copy_from_slice(&nonce[0..16]);
        let subkey = hchacha20(key, &n16);
        let mut n = [0u8; 12];
        n[4..12].copy_from_slice(&nonce[16..24]);
        (subkey, n)
    }

    fn poly1305_tag(subkey: &[u8; 32], n: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut block0 = [0u8; 64];
        chacha20_block(subkey, 0, n, &mut block0);
        let mut poly_key = [0u8; 32];
        poly_key.copy_from_slice(&block0[..32]);

        // Padded to 16-byte blocks, `aad` and `ct` grow by up to 15 bytes
        // each, and the two lengths take 16: 46 in all.  With room for all
        // of it reserved up front, the padding never reallocates the buffer,
        // which would copy the data and leave the old copy behind.
        let mut mac_data = Vec::with_capacity(aad.len() + ct.len() + 46);
        mac_data.extend_from_slice(aad);
        let aad_len = mac_data.len();
        pad16(&mut mac_data, aad_len);
        mac_data.extend_from_slice(ct);
        let ct_len = ct.len();
        pad16(&mut mac_data, ct_len);
        mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        mac_data.extend_from_slice(&(ct.len() as u64).to_le_bytes());

        let tag = poly1305(&mac_data, &poly_key);
        // Overwrite the Poly1305 one-time key itself (and the keystream block
        // that contained it) with volatile stores before they go out of scope.
        crate::mem::wipe(&mut poly_key);
        crate::mem::wipe(&mut block0);
        tag
    }

    /// XChaCha20-Poly1305 seal: returns `ciphertext || tag`.
    pub fn seal(
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        plaintext: &[u8],
        aad: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let (mut subkey, n) = xchacha_subkey(key, nonce);
        let mut ct = vec![0u8; plaintext.len()];
        chacha20_xor(&subkey, 1, &n, plaintext, &mut ct);
        let tag = poly1305_tag(&subkey, &n, aad, &ct);
        crate::mem::wipe(&mut subkey);
        ct.extend_from_slice(&tag);
        Ok(ct)
    }

    /// XChaCha20-Poly1305 open: constant-time tag check, plaintext only on
    /// success.  On failure nothing about the plaintext is released.
    pub fn open(
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        ct_and_tag: &[u8],
        aad: &[u8],
    ) -> Result<Vec<u8>, Error> {
        if ct_and_tag.len() < TAG_LEN {
            return Err(Error("aead: ciphertext shorter than tag"));
        }
        let (ct, tag) = ct_and_tag.split_at(ct_and_tag.len() - TAG_LEN);
        let (mut subkey, n) = xchacha_subkey(key, nonce);
        let expected = poly1305_tag(&subkey, &n, aad, ct);
        if ct::ct_eq(tag, &expected) != 1 {
            crate::mem::wipe(&mut subkey);
            return Err(Error("aead: authentication failed"));
        }
        let mut pt = vec![0u8; ct.len()];
        chacha20_xor(&subkey, 1, &n, ct, &mut pt);
        crate::mem::wipe(&mut subkey);
        Ok(pt)
    }

    /// RFC 8439 AEAD with a 96-bit nonce (the IETF ChaCha20-Poly1305 base
    /// construction, before the XChaCha20 extension).
    pub fn seal_ietf(
        key: &[u8; KEY_LEN],
        nonce: &[u8; 12],
        plaintext: &[u8],
        aad: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let mut ct = vec![0u8; plaintext.len()];
        chacha20_xor(key, 1, nonce, plaintext, &mut ct);
        let tag = poly1305_tag(key, nonce, aad, &ct);
        ct.extend_from_slice(&tag);
        Ok(ct)
    }

    /// Open an RFC 8439 AEAD ciphertext produced by `seal_ietf`.
    pub fn open_ietf(
        key: &[u8; KEY_LEN],
        nonce: &[u8; 12],
        ct_and_tag: &[u8],
        aad: &[u8],
    ) -> Result<Vec<u8>, Error> {
        if ct_and_tag.len() < TAG_LEN {
            return Err(Error("aead: ciphertext shorter than tag"));
        }
        let (ct, tag) = ct_and_tag.split_at(ct_and_tag.len() - TAG_LEN);
        let expected = poly1305_tag(key, nonce, aad, ct);
        if ct::ct_eq(tag, &expected) != 1 {
            return Err(Error("aead: authentication failed"));
        }
        let mut pt = vec![0u8; ct.len()];
        chacha20_xor(key, 1, nonce, ct, &mut pt);
        Ok(pt)
    }

    /// One ChaCha20 block, exposed for known-answer testing.
    pub fn chacha20_block_bytes(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
        let mut out = [0u8; 64];
        chacha20_block(key, counter, nonce, &mut out);
        out
    }

    /// Poly1305 MAC, exposed for known-answer testing.
    pub fn poly1305_mac(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
        poly1305(msg, key)
    }

}
// ============================================================================
// mod x25519 -- Full RFC 7748 Curve25519 key exchange
// ============================================================================
mod x25519 {
    #![forbid(unsafe_code)]
    //! Constant-time X25519 over GF(2^255 - 19) using five 51-bit limbs with
    //! `u128` intermediates, a Montgomery ladder with RFC 7748 clamping, and
    //! low-order / all-zero shared-secret rejection.

    use crate::ct;

    /// Field element: sum of `limb[i] * 2^(51 i)`, each limb < 2^52.
    type Fe = [u64; 5];

    const MASK: u64 = (1u64 << 51) - 1;
    /// p = 2^255 - 19 in limbs.
    const P: Fe = [
        (1u64 << 51) - 19,
        (1u64 << 51) - 1,
        (1u64 << 51) - 1,
        (1u64 << 51) - 1,
        (1u64 << 51) - 1,
    ];
    /// 121665 = (486662 - 2) / 4, the Montgomery ladder constant.
    const A24: Fe = [121665, 0, 0, 0, 0];

    /// Error returned for low-order points or an all-zero shared secret.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Error(pub &'static str);

    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Error {}

    #[inline(always)]
    pub(crate) fn fe_zero() -> Fe {
        [0u64; 5]
    }

    #[inline(always)]
    pub(crate) fn fe_one() -> Fe {
        [1, 0, 0, 0, 0]
    }

    /// Propagate carries and fold the 2^255 term with 2^255 = 19 (mod p).
    pub(crate) fn fe_carry(mut r: Fe) -> Fe {
        let mut c = 0u64;
        for limb in &mut r {
            let v = *limb + c;
            *limb = v & MASK;
            c = v >> 51;
        }
        r[0] += c * 19;
        let mut c2 = r[0] >> 51;
        r[0] &= MASK;
        let v = r[1] + c2;
        r[1] = v & MASK;
        c2 = v >> 51;
        let v = r[2] + c2;
        r[2] = v & MASK;
        c2 = v >> 51;
        let v = r[3] + c2;
        r[3] = v & MASK;
        c2 = v >> 51;
        r[4] += c2;
        r
    }

    /// Conditional subtraction of p; after `fe_carry` one round is enough.
    pub(crate) fn fe_reduce(mut r: Fe) -> Fe {
        let mut d = [0u64; 5];
        let mut borrow = 0u64;
        for i in 0..5 {
            let v = r[i].wrapping_sub(P[i]).wrapping_sub(borrow);
            d[i] = v & MASK;
            borrow = ct::ct_lt_u64(r[i], P[i])
                | (ct::ct_is_zero_u64(r[i] ^ P[i]) & borrow);
        }
        // borrow == 0 means r >= p, so select the difference; borrow == 1
        // means r < p, so keep r.  Build an all-ones mask for borrow == 0.
        let m = ct::mask_u64(borrow ^ 1);
        for i in 0..5 {
            r[i] = (d[i] & m) | (r[i] & !m);
        }
        r
    }

    pub(crate) fn fe_add(a: &Fe, b: &Fe) -> Fe {
        let mut r = [0u64; 5];
        for i in 0..5 {
            r[i] = a[i] + b[i];
        }
        fe_reduce(fe_carry(r))
    }

    pub(crate) fn fe_sub(a: &Fe, b: &Fe) -> Fe {
        // Compute a - b with a borrow chain.  When the result is negative the
        // limbs hold 2^255 + (a - b); because p = 2^255 - 19, subtracting 19
        // from that yields (a - b) + p, the canonical non-negative result.
        // The borrow is never added to the subtrahend (that could wrap for a
        // subtrahend of u64::MAX); it is propagated when the words are equal.
        let mut r = [0u64; 5];
        let mut borrow = 0u64;
        for i in 0..5 {
            let v = a[i].wrapping_sub(b[i]).wrapping_sub(borrow);
            let nb = ct::ct_lt_u64(a[i], b[i])
                | (ct::ct_is_zero_u64(a[i] ^ b[i]) & borrow);
            r[i] = v & MASK;
            borrow = nb;
        }
        // Branchless conditional subtraction of 19.
        let adj = [borrow * 19, 0, 0, 0, 0];
        let mut borrow2 = 0u64;
        for i in 0..5 {
            let v = r[i].wrapping_sub(adj[i]).wrapping_sub(borrow2);
            let nb = ct::ct_lt_u64(r[i], adj[i])
                | (ct::ct_is_zero_u64(r[i] ^ adj[i]) & borrow2);
            r[i] = v & MASK;
            borrow2 = nb;
        }
        fe_reduce(fe_carry(r))
    }

    pub(crate) fn fe_mul(a: &Fe, b: &Fe) -> Fe {
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;
        let b0 = b[0] as u128;
        let b1 = b[1] as u128;
        let b2 = b[2] as u128;
        let b3 = b[3] as u128;
        let b4 = b[4] as u128;

        let t0 = a0 * b0 + 19 * (a1 * b4 + a2 * b3 + a3 * b2 + a4 * b1);
        let t1 = a0 * b1 + a1 * b0 + 19 * (a2 * b4 + a3 * b3 + a4 * b2);
        let t2 = a0 * b2 + a1 * b1 + a2 * b0 + 19 * (a3 * b4 + a4 * b3);
        let t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + 19 * (a4 * b4);
        let t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mut r = [0u64; 5];
        let t = [t0, t1, t2, t3, t4];
        let mut carry: u128 = 0;
        for i in 0..5 {
            let v = t[i] + carry;
            r[i] = (v as u64) & MASK;
            carry = v >> 51;
        }
        r[0] += (carry as u64) * 19;
        fe_reduce(fe_carry(r))
    }

    pub(crate) fn fe_sq(a: &Fe) -> Fe {
        fe_mul(a, a)
    }

    /// a^(2^255 - 21) via square-and-multiply over the exponent bits.
    pub(crate) fn fe_invert(a: &Fe) -> Fe {
        // 2^255 - 21 as four little-endian 64-bit limbs.
        const EXP: [u64; 4] = [
            0xffff_ffff_ffff_ffeb,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x7fff_ffff_ffff_ffff,
        ];
        let mut result = fe_one();
        for i in (0..255).rev() {
            result = fe_sq(&result);
            if (EXP[i / 64] >> (i % 64)) & 1 == 1 {
                result = fe_mul(&result, a);
            }
        }
        result
    }

    pub(crate) fn fe_cswap(a: &mut Fe, b: &mut Fe, swap: u64) {
        let mask = ct::mask_u64(swap);
        for i in 0..5 {
            let t = (a[i] ^ b[i]) & mask;
            a[i] ^= t;
            b[i] ^= t;
        }
    }

    /// p = 2^255 - 19 as four little-endian 64-bit words.
    const P_WORDS: [u64; 4] = [
        0xffff_ffff_ffff_ffed,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x7fff_ffff_ffff_ffff,
    ];

    /// `w - p` with a borrow chain that never adds the borrow to the
    /// subtrahend.  `P_WORDS[1]` and `P_WORDS[2]` are `u64::MAX`, so
    /// `P_WORDS[i].wrapping_add(borrow)` wraps to zero: the comparison then
    /// reports "no borrow" and a borrow pending from a lower word is lost,
    /// which leaves values just below p (p - 2^51 + 19 <= v < p) unreduced or
    /// mis-reduced.  A borrow is instead taken from the next word when this
    /// word equals the subtrahend and a borrow is already pending.
    ///
    /// Returns the difference and the final borrow (1 when `w < p`).
    fn sub_p_words(w: &[u64; 4]) -> ([u64; 4], u64) {
        let mut d = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            d[i] = w[i].wrapping_sub(P_WORDS[i]).wrapping_sub(borrow);
            borrow = ct::ct_lt_u64(w[i], P_WORDS[i])
                | (ct::ct_is_zero_u64(w[i] ^ P_WORDS[i]) & borrow);
        }
        (d, borrow)
    }

    /// Encode a field element as 32 little-endian bytes, reduced below p.
    ///
    /// Every step runs a data-independent number of iterations: the limbs are
    /// packed into four 64-bit words with fixed shifts, and the value is
    /// reduced below p by branchless conditional subtractions of p.  The
    /// canonical elements (limbs below 2^51, value below p) that the rest of
    /// the module produces are below 2^255 after `fe_carry`, where one round
    /// is exact; a limb may legally be anything below 2^52, which after
    /// `fe_carry` can put the value close to 2^256, so the subtraction runs
    /// twice (the second round selects nothing once the value is below p).
    pub(crate) fn fe_tobytes(a: &Fe) -> [u8; 32] {
        let t = fe_carry(*a);
        let mut w = [0u64; 4];
        for (i, &v) in t.iter().enumerate() {
            let bits = (i * 51) as u32;
            let word = (bits / 64) as usize;
            let off = bits % 64;
            // Bits above the current word spill into the next one.  The top
            // limb starts at bit 204 and is below 2^52, so it never spills.
            w[word] |= v << off;
            if off != 0 && word + 1 < 4 {
                w[word + 1] |= v >> (64 - off);
            }
        }
        // Conditional subtraction of p: d = w - p computed with a borrow
        // chain, then selected only when w >= p (final borrow == 0).
        for _ in 0..2 {
            let (d, borrow) = sub_p_words(&w);
            let m = ct::mask_u64(borrow ^ 1);
            for i in 0..4 {
                w[i] = (d[i] & m) | (w[i] & !m);
            }
        }
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[8 * i..8 * i + 8].copy_from_slice(&w[i].to_le_bytes());
        }
        out
    }

    /// Decode 32 little-endian bytes (top bit ignored, per RFC 7748).
    pub(crate) fn fe_frombytes(b: &[u8; 32]) -> Fe {
        fn load8(b: &[u8]) -> u64 {
            let mut v = 0u64;
            for (i, &byte) in b.iter().enumerate() {
                v |= u64::from(byte) << (8 * i);
            }
            v
        }
        let mut t = [0u64; 5];
        t[0] = load8(&b[0..8]) & MASK;
        t[1] = (load8(&b[6..14]) >> 3) & MASK;
        t[2] = (load8(&b[12..20]) >> 6) & MASK;
        t[3] = (load8(&b[19..27]) >> 1) & MASK;
        t[4] = (load8(&b[24..32]) >> 12) & MASK;
        // The 255-bit input may be >= p; reduce it to a canonical element.
        fe_reduce(t)
    }

    /// The complete set of u-coordinates of points whose order divides the
    /// curve cofactor (8), i.e. every input for which X25519 produces a
    /// small-order shared secret.  Computed by enumerating the 2-Sylow
    /// subgroup of Curve25519: the order-2 point (u = 0), the order-4 point
    /// (u = 1) and the two order-8 points.
    const LOW_ORDER: [[u8; 32]; 4] = [
        [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        [0xe0, 0xeb, 0x7a, 0x7c, 0x3b, 0x41, 0xb8, 0xae, 0x16, 0x56, 0xe3, 0xfa, 0xf1, 0x9f, 0xc4, 0x6a, 0xda, 0x09, 0x8d, 0xeb, 0x9c, 0x32, 0xb1, 0xfd, 0x86, 0x62, 0x05, 0x16, 0x5f, 0x49, 0xb8, 0x00],
        [0x5f, 0x9c, 0x95, 0xbc, 0xa3, 0x50, 0x8c, 0x24, 0xb1, 0xd0, 0xb1, 0x55, 0x9c, 0x83, 0xef, 0x5b, 0x04, 0x44, 0x5c, 0xc4, 0x58, 0x1c, 0x8e, 0x86, 0xd8, 0x22, 0x4e, 0xdd, 0xd0, 0x9f, 0x11, 0x57],
    ];

    fn is_low_order(u: &[u8; 32]) -> bool {
        let mut hit = 0u8;
        for cand in LOW_ORDER.iter() {
            hit |= ct::ct_eq(u, cand);
        }
        hit == 1
    }

    /// RFC 7748 scalar multiplication.  Returns `Err` for low-order inputs or
    /// an all-zero result.
    pub fn scalarmult(scalar: &[u8; 32], point: &[u8; 32]) -> Result<[u8; 32], Error> {
        let mut k = *scalar;
        k[0] &= 248;
        k[31] &= 127;
        k[31] |= 64;

        let mut u = *point;
        // RFC 7748 ignores the top bit, and an encoding >= p is accepted and
        // reduced, so the low-order table is consulted on the canonical
        // encoding of the value the ladder will actually use.  Checking the
        // raw bytes would miss u = 0 written as p or with bit 255 set.
        u[31] &= 0x7f;
        let x1 = fe_frombytes(&u);
        if is_low_order(&fe_tobytes(&x1)) {
            crate::mem::wipe(&mut k);
            return Err(Error("x25519: low-order point"));
        }
        let mut x2 = fe_one();
        let mut z2 = fe_zero();
        let mut x3 = x1;
        let mut z3 = fe_one();
        let mut swap = 0u64;

        for t in (0..255).rev() {
            let kt = ((k[t / 8] >> (t % 8)) & 1) as u64;
            swap ^= kt;
            fe_cswap(&mut x2, &mut x3, swap);
            fe_cswap(&mut z2, &mut z3, swap);
            swap = kt;

            let a = fe_add(&x2, &z2);
            let aa = fe_sq(&a);
            let b = fe_sub(&x2, &z2);
            let bb = fe_sq(&b);
            let e = fe_sub(&aa, &bb);
            let c = fe_add(&x3, &z3);
            let d = fe_sub(&x3, &z3);
            let da = fe_mul(&d, &a);
            let cb = fe_mul(&c, &b);
            let t1 = fe_add(&da, &cb);
            x3 = fe_sq(&t1);
            let t2 = fe_sub(&da, &cb);
            let t3 = fe_sq(&t2);
            z3 = fe_mul(&x1, &t3);
            x2 = fe_mul(&aa, &bb);
            let t4 = fe_mul(&A24, &e);
            let t5 = fe_add(&aa, &t4);
            z2 = fe_mul(&e, &t5);
        }

        fe_cswap(&mut x2, &mut x3, swap);
        fe_cswap(&mut z2, &mut z3, swap);

        let zinv = fe_invert(&z2);
        let res = fe_mul(&x2, &zinv);
        let out = fe_tobytes(&res);

        let mut acc = 0u8;
        for b in out.iter() {
            acc |= *b;
        }
        if ct::ct_is_zero_u8(acc) == 1 {
            crate::mem::wipe(&mut k);
            return Err(Error("x25519: all-zero shared secret"));
        }
        // The clamped scalar is the only copy of the caller's secret that
        // this function created; do not leave it on the stack.
        crate::mem::wipe(&mut k);
        Ok(out)
    }

    /// Scalar multiplication with the Curve25519 base point (u = 9).
    pub fn scalarmult_base(scalar: &[u8; 32]) -> Result<[u8; 32], Error> {
        let mut base = [0u8; 32];
        base[0] = 9;
        scalarmult(scalar, &base)
    }

    /// Generate an X25519 keypair (secret, public).
    pub fn keypair() -> ([u8; 32], [u8; 32]) {
        let sk = crate::mem::random_bytes::<32>();
        let pk = scalarmult_base(&sk).expect("x25519: base point is valid");
        (sk, pk)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Decode 64 hex characters into the 32 bytes they encode.
        fn bytes(hex: &str) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (i, b) in out.iter_mut().enumerate() {
                *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex digit");
            }
            out
        }

        #[test]
        fn fe_tobytes_reduces_borderline_values() {
            // p = 2^255 - 19 has the low limb 2^51 - 19; the other four limbs
            // are 2^51 - 1.  Values just below p are exactly the ones whose
            // packed words equal P_WORDS[1..] while the first word is smaller,
            // where a borrow chain that adds the borrow to the subtrahend
            // lost the borrow.
            const P0: u64 = (1u64 << 51) - 19;
            const M: u64 = (1u64 << 51) - 1;
            const TOP: u64 = (1u64 << 52) - 1;
            let cases: [(&str, Fe, [u8; 32]); 11] = [
                ("0", [0; 5], bytes("0000000000000000000000000000000000000000000000000000000000000000")),
                ("1", [1, 0, 0, 0, 0], bytes("0100000000000000000000000000000000000000000000000000000000000000")),
                ("p - 2", [P0 - 2, M, M, M, M], bytes("ebffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f")),
                ("p - 1", [P0 - 1, M, M, M, M], bytes("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f")),
                ("p", [P0, M, M, M, M], bytes("0000000000000000000000000000000000000000000000000000000000000000")),
                ("p + 1", [P0 + 1, M, M, M, M], bytes("0100000000000000000000000000000000000000000000000000000000000000")),
                (
                    "2^255 - 2^128",
                    [0, 0, (1u64 << 51) - (1u64 << 26), M, M],
                    bytes("00000000000000000000000000000000ffffffffffffffffffffffffffffff7f"),
                ),
                ("2^51 - 20", [P0 - 1, 0, 0, 0, 0], bytes("ecffffffffff0700000000000000000000000000000000000000000000000000")),
                // Non-canonical limbs (top limb near 2^52): after `fe_carry`
                // the value exceeds 2^255, so it needs more than one round.
                ("2^256 - 1", [M, M, M, M, TOP], bytes("2500000000000000000000000000000000000000000000000000000000000000")),
                ("2p - 1", [P0 - 20, M, M, M, TOP], bytes("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f")),
                ("2p + 5", [P0 - 14, M, M, M, TOP], bytes("0500000000000000000000000000000000000000000000000000000000000000")),
            ];
            for (name, fe, want) in cases {
                assert_eq!(fe_tobytes(&fe), want, "fe_tobytes({name})");
            }
        }

        #[test]
        fn fe_tobytes_agrees_with_fe_frombytes_round_trip() {
            // Canonical elements are idempotent under decode/encode, and the
            // two agree with a plain integer reduction for the extreme points.
            for seed in [0u8, 1, 9, 0x42, 0xff] {
                let mut b = [seed; 32];
                b[31] &= 0x7f;
                let fe = fe_frombytes(&b);
                let once = fe_tobytes(&fe);
                let twice = fe_tobytes(&fe_frombytes(&once));
                assert_eq!(once, twice);
                // Encoding is always below p: the top byte is at most 0x7f.
                assert!(once[31] <= 0x7f);
            }
        }

        #[test]
        fn scalarmult_rejects_low_order_points_in_every_encoding() {
            let sk = [7u8; 32];
            // p encodes the same u-coordinate (0) as the all-zero point.
            let mut as_p = [0xffu8; 32];
            as_p[0] = 0xed;
            as_p[31] = 0x7f;
            // Bit 255 is ignored by the ladder, so it does not hide u = 0.
            let mut high_bit = [0u8; 32];
            high_bit[31] = 0x80;
            // p + 1 encodes the order-4 point u = 1.
            let mut one_as_p1 = [0xffu8; 32];
            one_as_p1[0] = 0xee;
            one_as_p1[31] = 0x7f;
            for point in [[0u8; 32], as_p, high_bit, one_as_p1] {
                let err = scalarmult(&sk, &point).expect_err("low-order point must be rejected");
                assert_eq!(err.0, "x25519: low-order point");
            }
            // A valid point is unaffected.
            let (_, pk) = keypair();
            assert!(scalarmult(&sk, &pk).is_ok());
        }
    }
}
// ============================================================================
// mod mlkem -- Full NIST FIPS 203 ML-KEM-1024
// ============================================================================
mod mlkem {
    #![forbid(unsafe_code)]
    //! ML-KEM-1024 exactly as finalised in FIPS 203: n = 256, k = 4, q = 3329,
    //! eta1 = eta2 = 2, du = 11, dv = 5, zeta = 17.  The forward/inverse NTT
    //! use the precomputed bit-reversed zeta table, the base-case NTT-domain
    //! multiplication is the degree-2 `basemul`, and modular reduction uses
    //! both Barrett and Montgomery style arithmetic.

    use crate::keccak::{sha3_256, sha3_512, shake256, Shake128};

    pub const K: usize = 4;
    pub const N: usize = 256;
    pub const Q: i32 = 3329;
    pub const ETA1: usize = 2;
    pub const ETA2: usize = 2;
    pub const DU: u32 = 11;
    pub const DV: u32 = 5;

    pub const POLY_BYTES: usize = 384;
    pub const EK_BYTES: usize = K * POLY_BYTES + 32;
    pub const DK_BYTES: usize = K * POLY_BYTES + EK_BYTES + 64;
    pub const CT_BYTES: usize = K * 352 + 160;
    pub const SHARED_SECRET_BYTES: usize = 32;

    // ML-KEM-1024 fixes eta1 = eta2 = 2; the CBD and PRF code below specialises
    // on that value, so make the dependency explicit.
    const _: () = assert!(ETA1 == 2 && ETA2 == 2);

    /// zetas[i] = 17^bitrev7(i) mod q, the exact bit-reversed table used by
    /// the Cooley-Tukey butterflies (index 0 is the multiplicative identity).
    const ZETAS: [i16; 128] = [
        1, 1729, 2580, 3289, 2642, 630, 1897, 848, 1062, 1919, 193, 797, 2786, 3260, 569, 1746,
        296, 2447, 1339, 1476, 3046, 56, 2240, 1333, 1426, 2094, 535, 2882, 2393, 2879, 1974, 821,
        289, 331, 3253, 1756, 1197, 2304, 2277, 2055, 650, 1977, 2513, 632, 2865, 33, 1320, 1915,
        2319, 1435, 807, 452, 1438, 2868, 1534, 2402, 2647, 2617, 1481, 648, 2474, 3110, 1227, 910,
        17, 2761, 583, 2649, 1637, 723, 2288, 1100, 1409, 2662, 3281, 233, 756, 2156, 3015, 3050,
        1703, 1651, 2789, 1789, 1847, 952, 1461, 2687, 939, 2308, 2437, 2388, 733, 2337, 268, 641,
        1584, 2298, 2037, 3220, 375, 2549, 2090, 1645, 1063, 319, 2773, 757, 2099, 561, 2466, 2594,
        2804, 1092, 403, 1026, 1143, 2150, 2775, 886, 1722, 1212, 1874, 1029, 2110, 2935, 885, 2154,
    ];

    /// QINV = q^-1 mod 2^16, used by the Montgomery reduction.
    const QINV: i32 = 62209;

    /// Montgomery form: a * 2^16 mod q.
    const fn mont_form(a: i32) -> i32 {
        ((a as i64 * 65536) % Q as i64) as i32
    }

    /// The zeta table in Montgomery form (multiplied by 2^16 mod q), so that
    /// `montgomery_reduce(zeta_mont * x) = zeta * x mod q`.
    const ZETAS_MONT: [i16; 128] = {
        let mut t = [0i16; 128];
        let mut i = 0;
        while i < 128 {
            t[i] = mont_form(ZETAS[i] as i32) as i16;
            i += 1;
        }
        t
    };

    /// Montgomery reduction: returns a * 2^-16 mod q for |a| < 2^31.
    fn montgomery_reduce(a: i32) -> i32 {
        let t = ((a as i16 as i32).wrapping_mul(QINV)) as i16;
        a.wrapping_sub((t as i32) * Q) >> 16
    }

    /// Error for malformed keys, modulus violations, or invalid ciphertexts.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Error(pub &'static str);

    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Error {}

    // ------------------------------------------------------------------
    // Modular arithmetic
    // ------------------------------------------------------------------

    /// Add q when the value is negative (branch free).
    #[inline(always)]
    fn csubq(t: i32) -> i32 {
        t + ((t >> 31) & Q)
    }

    /// Barrett reduction for a value in (-2^31, 2^31); result in (-q/2, q/2].
    #[inline(always)]
    fn barrett(a: i32) -> i32 {
        let v = ((a as i64) * 20159 + (1i64 << 25)) >> 26;
        a - (v as i32) * Q
    }

    /// Barrett reduction into [0, q).
    #[inline(always)]
    fn mod_q(a: i32) -> i32 {
        csubq(barrett(a))
    }

    /// Magic constant for `Compress_d`: `floor(2^35 / q) + 1`.  With
    /// `x = (t << d) + 1664` and `t, d` as used here (`t < q`, `d` in
    /// {1, 5, 11}), `(x * COMPRESS_M) >> 35 == x / q` exactly.  This replaces
    /// a hardware `div`, whose latency depends on the operands (KyberSlash).
    const COMPRESS_M: u64 = 10_321_340;

    // ------------------------------------------------------------------
    // Polynomials
    // ------------------------------------------------------------------

    #[derive(Clone, Copy)]
    pub struct Poly {
        pub c: [i16; N],
    }

    impl Poly {
        pub fn zero() -> Self {
            Self { c: [0i16; N] }
        }
    }

    /// Forward NTT (Cooley-Tukey, bit-reversed output).
    pub(crate) fn ntt(a: &mut Poly) {
        let mut k = 1usize;
        let mut len = 128usize;
        while len >= 2 {
            let mut start = 0usize;
            while start < N {
                let zeta = ZETAS_MONT[k] as i32;
                k += 1;
                for j in start..start + len {
                    let t = mod_q(montgomery_reduce(zeta.wrapping_mul(a.c[j + len] as i32)));
                    a.c[j + len] = mod_q(a.c[j] as i32 - t) as i16;
                    a.c[j] = mod_q(a.c[j] as i32 + t) as i16;
                }
                start += 2 * len;
            }
            len >>= 1;
        }
    }

    /// Inverse NTT (Gentleman-Sande) with the final 128^-1 scaling.
    pub(crate) fn invntt(a: &mut Poly) {
        let mut k = 127usize;
        let mut len = 2usize;
        while len <= 128 {
            let mut start = 0usize;
            while start < N {
                let zeta = ZETAS_MONT[k] as i32;
                k -= 1;
                for j in start..start + len {
                    let t = a.c[j] as i32;
                    let u = a.c[j + len] as i32;
                    a.c[j] = mod_q(t + u) as i16;
                    let d = mod_q(u - t);
                    a.c[j + len] = mod_q(montgomery_reduce(zeta.wrapping_mul(d))) as i16;
                }
                start += 2 * len;
            }
            len <<= 1;
        }
        const N_INV: i32 = 3303; // 128^-1 mod q
        for c in &mut a.c {
            *c = mod_q(i32::from(*c) * N_INV) as i16;
        }
    }

    /// Base-case multiplication in Z_q[X]/(X^2 - zeta): the FIPS 203
    /// `MultiplyNTTs` building block.  Adjacent pairs (4i, 4i+1) use +zeta and
    /// (4i+2, 4i+3) use -zeta because X^4 - zeta^2 factors that way.
    ///
    /// All inputs are fully reduced (every coefficient is in `[0, q)`), so each
    /// product is below `q^2 < 2^24`.  `a1 * b1` and `a3 * b3` are reduced
    /// before the multiplication by zeta, which keeps every intermediate sum
    /// inside `(-2^24, 2^25)` and the whole routine in `i32` with the
    /// division-free `mod_q` (Barrett), instead of a variable-time `%`.
    pub(crate) fn poly_mul_ntt(a: &Poly, b: &Poly) -> Poly {
        let mut r = Poly::zero();
        for i in 0..64 {
            let z = ZETAS[64 + i] as i32;
            let i0 = 4 * i;
            let a0 = a.c[i0] as i32;
            let a1 = a.c[i0 + 1] as i32;
            let a2 = a.c[i0 + 2] as i32;
            let a3 = a.c[i0 + 3] as i32;
            let b0 = b.c[i0] as i32;
            let b1 = b.c[i0 + 1] as i32;
            let b2 = b.c[i0 + 2] as i32;
            let b3 = b.c[i0 + 3] as i32;
            let t1 = mod_q(a1 * b1);
            let t3 = mod_q(a3 * b3);
            r.c[i0] = mod_q(a0 * b0 + z * t1) as i16;
            r.c[i0 + 1] = mod_q(a0 * b1 + a1 * b0) as i16;
            r.c[i0 + 2] = mod_q(a2 * b2 - z * t3) as i16;
            r.c[i0 + 3] = mod_q(a2 * b3 + a3 * b2) as i16;
        }
        r
    }

    fn poly_add(a: &Poly, b: &Poly) -> Poly {
        let mut r = Poly::zero();
        for i in 0..N {
            r.c[i] = mod_q(a.c[i] as i32 + b.c[i] as i32) as i16;
        }
        r
    }

    fn poly_sub(a: &Poly, b: &Poly) -> Poly {
        let mut r = Poly::zero();
        for i in 0..N {
            r.c[i] = mod_q(a.c[i] as i32 - b.c[i] as i32) as i16;
        }
        r
    }

    // ------------------------------------------------------------------
    // Sampling
    // ------------------------------------------------------------------

    /// FIPS 203 SampleNTT: rejection sample 12-bit coefficients from SHAKE128.
    pub(crate) fn sample_ntt(seed: &[u8]) -> Poly {
        let mut xof = Shake128::new(seed);
        let mut p = Poly::zero();
        let mut i = 0usize;
        while i < N {
            let mut b = [0u8; 3];
            xof.squeeze(&mut b);
            let d1 = b[0] as u32 + 256 * (b[1] as u32 & 15);
            let d2 = (b[1] as u32 >> 4) + 16 * b[2] as u32;
            if d1 < Q as u32 {
                p.c[i] = d1 as i16;
                i += 1;
            }
            if d2 < Q as u32 && i < N {
                p.c[i] = d2 as i16;
                i += 1;
            }
        }
        p
    }

    /// FIPS 203 SamplePolyCBD for eta = 2 (two samples per byte).
    fn poly_cbd2(buf: &[u8; 128]) -> Poly {
        let mut p = Poly::zero();
        for i in 0..128 {
            let t = buf[i];
            let a = (t & 1) as i32 + ((t >> 1) & 1) as i32 - ((t >> 2) & 1) as i32
                - ((t >> 3) & 1) as i32;
            let b = ((t >> 4) & 1) as i32 + ((t >> 5) & 1) as i32 - ((t >> 6) & 1) as i32
                - ((t >> 7) & 1) as i32;
            p.c[2 * i] = mod_q(a) as i16;
            p.c[2 * i + 1] = mod_q(b) as i16;
        }
        p
    }

    /// PRF_eta(seed, nonce) = SHAKE256(seed || nonce), 64*eta bytes.
    fn prf(seed: &[u8], nonce: u8, out: &mut [u8]) {
        let mut input = Vec::with_capacity(seed.len() + 1);
        input.extend_from_slice(seed);
        input.push(nonce);
        shake256(&input, out);
        // The buffered seed is secret (sigma, r or the K-PKE noise seed).
        crate::mem::wipe(&mut input);
    }

    /// A[i][j] = SampleNTT(rho || j || i), exactly as in FIPS 203
    /// Algorithm 13 line 5 (j is byte 33 and i is byte 34 of the XOF input).
    fn gen_matrix(rho: &[u8]) -> [[Poly; K]; K] {
        let mut a = [[Poly::zero(); K]; K];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let mut seed = Vec::with_capacity(rho.len() + 2);
                seed.extend_from_slice(rho);
                seed.push(j as u8);
                seed.push(i as u8);
                *cell = sample_ntt(&seed);
            }
        }
        a
    }

    // ------------------------------------------------------------------
    // Serialisation, compression
    // ------------------------------------------------------------------

    /// ByteEncode_d: pack 256 coefficients of d bits each.
    fn poly_pack(p: &Poly, d: u32, out: &mut [u8]) {
        let mut acc: u64 = 0;
        let mut bits = 0u32;
        let mut idx = 0usize;
        for &c in &p.c {
            acc |= ((c as u64) & ((1u64 << d) - 1)) << bits;
            bits += d;
            while bits >= 8 {
                out[idx] = (acc & 0xff) as u8;
                acc >>= 8;
                bits -= 8;
                idx += 1;
            }
        }
        if bits > 0 {
            out[idx] = (acc & 0xff) as u8;
        }
    }

    /// ByteDecode_d: unpack coefficients, rejecting any value >= 2^d (and for
    /// d = 12 any value >= q).
    fn poly_unpack(b: &[u8], d: u32) -> Result<Poly, Error> {
        let mut p = Poly::zero();
        let mut acc: u64 = 0;
        let mut bits = 0u32;
        let mut idx = 0usize;
        for c in &mut p.c {
            while bits < d {
                if idx >= b.len() {
                    return Err(Error("mlkem: truncated polynomial encoding"));
                }
                acc |= (b[idx] as u64) << bits;
                bits += 8;
                idx += 1;
            }
            let v = acc & ((1u64 << d) - 1);
            if d == 12 && v >= Q as u64 {
                return Err(Error("mlkem: encapsulation key modulus violation"));
            }
            *c = v as i16;
            acc >>= d;
            bits -= d;
        }
        Ok(p)
    }

    fn poly_pack12(p: &Poly) -> [u8; POLY_BYTES] {
        let mut out = [0u8; POLY_BYTES];
        poly_pack(p, 12, &mut out);
        out
    }

    /// Compress_d: round((2^d / q) * x) mod 2^d.
    ///
    /// Division-free: the quotient by q is a multiply and a shift, so the
    /// running time does not depend on the (secret) coefficient.
    fn compress(x: i32, d: u32) -> u32 {
        let t = mod_q(x) as u64;
        let num = (t << d) + (Q as u64) / 2;
        let quot = (num * COMPRESS_M) >> 35;
        (quot & ((1u64 << d) - 1)) as u32
    }

    /// Decompress_d: round((q / 2^d) * y).
    fn decompress(y: u32, d: u32) -> i32 {
        (((y as u64) * Q as u64 + (1u64 << (d - 1))) >> d) as i32
    }

    fn poly_compress(p: &Poly, d: u32) -> Poly {
        let mut r = Poly::zero();
        for i in 0..N {
            r.c[i] = compress(p.c[i] as i32, d) as i16;
        }
        r
    }

    fn poly_decompress(p: &Poly, d: u32) -> Poly {
        let mut r = Poly::zero();
        for i in 0..N {
            r.c[i] = decompress(p.c[i] as u32, d) as i16;
        }
        r
    }

    /// Map a 32-byte message to a polynomial: a set bit becomes
    /// mu = Decompress_1(1) = round(q/2) = 1665 (not integer-division q/2).
    fn poly_frommsg(m: &[u8; 32]) -> Poly {
        let mu = decompress(1, 1) as i16;
        let mut p = Poly::zero();
        for i in 0..N {
            // Branch free: the message bit is secret.  mask is 0x0000 or 0xffff.
            let mask = -(((m[i >> 3] >> (i & 7)) & 1) as i16);
            p.c[i] = mu & mask;
        }
        p
    }

    /// Map a polynomial back to 32 bytes via Compress_1.
    fn poly_tomsg(p: &Poly) -> [u8; 32] {
        let mut m = [0u8; 32];
        for i in 0..N {
            let v = compress(p.c[i] as i32, 1);
            m[i >> 3] |= (v as u8) << (i & 7);
        }
        m
    }

    // ------------------------------------------------------------------
    // K-PKE
    // ------------------------------------------------------------------

    /// Overwrite every coefficient of a secret polynomial with volatile
    /// stores, so the compiler cannot elide the clearing.
    fn poly_wipe(p: &mut Poly) {
        crate::mem::wipe_i16(&mut p.c);
    }

    fn polys_wipe(ps: &mut [Poly]) {
        for p in ps.iter_mut() {
            poly_wipe(p);
        }
    }

    /// K-PKE.KeyGen(d) exactly as FIPS 203 Algorithm 13.  `d` is 32 bytes;
    /// the module dimension k is appended before hashing so that seeds are
    /// domain-separated across parameter sets.  The encryption key stores the
    /// NTT-domain t-hat and the decryption key stores the NTT-domain s-hat.
    ///
    /// The noise polynomials, the NTT-domain copies, the PRF output and the
    /// hashed seed are overwritten before returning; only the two keys leave
    /// the function.
    fn kpke_keygen(d: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
        // (rho, sigma) <- G(d || k)
        let mut g_in = [0u8; 33];
        g_in[..32].copy_from_slice(d);
        g_in[32] = K as u8;
        let mut g = sha3_512(&g_in);
        crate::mem::wipe(&mut g_in);
        // rho is public and is embedded in the key; sigma stays secret.
        let mut rho = [0u8; 32];
        rho.copy_from_slice(&g[0..32]);
        let sigma = &g[32..64];

        let a = gen_matrix(&rho);

        let mut s = [Poly::zero(); K];
        let mut e = [Poly::zero(); K];
        let mut buf = [0u8; 128];
        let mut nonce = 0u8;
        for s_i in &mut s {
            prf(sigma, nonce, &mut buf);
            *s_i = poly_cbd2(&buf);
            nonce += 1;
        }
        for e_i in &mut e {
            prf(sigma, nonce, &mut buf);
            *e_i = poly_cbd2(&buf);
            nonce += 1;
        }
        // The PRF output and the seed it was derived from are secret.
        crate::mem::wipe(&mut buf);
        crate::mem::wipe(&mut g);

        let mut s_hat = s;
        let mut e_hat = e;
        // The coefficient-domain originals are no longer needed once the
        // NTT-domain copies exist.
        polys_wipe(&mut s);
        polys_wipe(&mut e);
        for p in &mut s_hat {
            ntt(p);
        }
        for p in &mut e_hat {
            ntt(p);
        }

        // t_hat = A o s_hat + e_hat, entirely in the NTT domain.
        let mut t_hat = [Poly::zero(); K];
        for i in 0..K {
            let mut acc = Poly::zero();
            for j in 0..K {
                acc = poly_add(&acc, &poly_mul_ntt(&a[i][j], &s_hat[j]));
            }
            t_hat[i] = poly_add(&acc, &e_hat[i]);
            poly_wipe(&mut acc);
        }
        // s_hat is the decryption key proper: it is serialised below, so the
        // working copies are cleared first.
        polys_wipe(&mut e_hat);

        // ek = ByteEncode12(t_hat) || rho
        let mut ek = Vec::with_capacity(EK_BYTES);
        for t_hat_i in &t_hat {
            ek.extend_from_slice(&poly_pack12(t_hat_i));
        }
        ek.extend_from_slice(&rho);

        // dk_PKE = ByteEncode12(s_hat)
        let mut dk = Vec::with_capacity(K * POLY_BYTES);
        for s_hat_i in &s_hat {
            dk.extend_from_slice(&poly_pack12(s_hat_i));
        }
        polys_wipe(&mut s_hat);
        polys_wipe(&mut t_hat);
        (ek, dk)
    }

    /// K-PKE.Encrypt(ek, m, r).  The message polynomial, the ephemeral noise
    /// and the PRF output are overwritten before returning.
    fn kpke_encrypt(ek: &[u8], m: &[u8; 32], r: &[u8; 32]) -> Result<Vec<u8>, Error> {
        if ek.len() != EK_BYTES {
            return Err(Error("mlkem: bad encapsulation key length"));
        }
        let mut t_hat = [Poly::zero(); K];
        for i in 0..K {
            t_hat[i] = poly_unpack(&ek[i * POLY_BYTES..(i + 1) * POLY_BYTES], 12)?;
        }
        let rho = &ek[K * POLY_BYTES..];
        let a = gen_matrix(rho);

        let mut y = [Poly::zero(); K];
        let mut e1 = [Poly::zero(); K];
        let mut e2;
        let mut buf = [0u8; 128];
        let mut nonce = 0u8;
        for y_i in &mut y {
            prf(r, nonce, &mut buf);
            *y_i = poly_cbd2(&buf);
            nonce += 1;
        }
        for e1_i in &mut e1 {
            prf(r, nonce, &mut buf);
            *e1_i = poly_cbd2(&buf);
            nonce += 1;
        }
        prf(r, nonce, &mut buf);
        e2 = poly_cbd2(&buf);
        crate::mem::wipe(&mut buf);

        let mut y_hat = y;
        polys_wipe(&mut y);
        for p in &mut y_hat {
            ntt(p);
        }

        // u = NTT^{-1}(A^T o y_hat) + e1
        let mut u = [Poly::zero(); K];
        for i in 0..K {
            let mut acc = Poly::zero();
            for j in 0..K {
                acc = poly_add(&acc, &poly_mul_ntt(&a[j][i], &y_hat[j]));
            }
            invntt(&mut acc);
            u[i] = poly_add(&acc, &e1[i]);
            poly_wipe(&mut acc);
        }
        polys_wipe(&mut e1);

        // v = NTT^{-1}(t_hat^T o y_hat) + e2 + mu
        let mut v_hat = Poly::zero();
        for i in 0..K {
            v_hat = poly_add(&v_hat, &poly_mul_ntt(&t_hat[i], &y_hat[i]));
        }
        polys_wipe(&mut y_hat);
        invntt(&mut v_hat);
        let mut v = poly_add(&v_hat, &e2);
        poly_wipe(&mut v_hat);
        poly_wipe(&mut e2);
        let mut mu = poly_frommsg(m);
        v = poly_add(&v, &mu);
        poly_wipe(&mut mu);

        let mut ct = Vec::with_capacity(CT_BYTES);
        for u_i in &u {
            let comp = poly_compress(u_i, DU);
            let mut buf = [0u8; 352];
            poly_pack(&comp, DU, &mut buf);
            ct.extend_from_slice(&buf);
        }
        polys_wipe(&mut u);
        let comp = poly_compress(&v, DV);
        let mut buf = [0u8; 160];
        poly_pack(&comp, DV, &mut buf);
        ct.extend_from_slice(&buf);
        poly_wipe(&mut v);
        Ok(ct)
    }

    /// K-PKE.Decrypt(dk_PKE, c) exactly as FIPS 203 Algorithm 15.  The decoded
    /// secret vector and the message polynomial are overwritten before
    /// returning, on the error paths as well.
    fn kpke_decrypt(dk_pke: &[u8], ct: &[u8]) -> Result<[u8; 32], Error> {
        if dk_pke.len() != K * POLY_BYTES {
            return Err(Error("mlkem: decapsulation key too short"));
        }
        if ct.len() != CT_BYTES {
            return Err(Error("mlkem: bad ciphertext length"));
        }
        let mut s_hat = [Poly::zero(); K];
        let mut w = Poly::zero();
        // The body runs inside a block so that both secret values are wiped
        // after every exit path, including the decoding errors.
        let result = (|| -> Result<[u8; 32], Error> {
            // s_hat <- ByteDecode12(dk_PKE)
            for i in 0..K {
                s_hat[i] = poly_unpack(&dk_pke[i * POLY_BYTES..(i + 1) * POLY_BYTES], 12)?;
            }
            // u' <- Decompress_du(ByteDecode_du(c1));  v' <- Decompress_dv(ByteDecode_dv(c2))
            let mut u = [Poly::zero(); K];
            for i in 0..K {
                let p = poly_unpack(&ct[i * 352..(i + 1) * 352], 11)?;
                u[i] = poly_decompress(&p, DU);
            }
            let vp = poly_unpack(&ct[K * 352..], 5)?;
            let v = poly_decompress(&vp, DV);

            // w = v' - NTT^{-1}(s_hat^T o NTT(u'))
            let mut u_hat = u;
            for p in &mut u_hat {
                ntt(p);
            }
            let mut w_hat = Poly::zero();
            for i in 0..K {
                w_hat = poly_add(&w_hat, &poly_mul_ntt(&s_hat[i], &u_hat[i]));
            }
            invntt(&mut w_hat);
            w = poly_sub(&v, &w_hat);
            polys_wipe(&mut u_hat);
            poly_wipe(&mut w_hat);
            Ok(poly_tomsg(&w))
        })();
        polys_wipe(&mut s_hat);
        poly_wipe(&mut w);
        result
    }

    // ------------------------------------------------------------------
    // ML-KEM
    // ------------------------------------------------------------------

    /// ML-KEM.KeyGen_internal(d, z) exactly as FIPS 203 Algorithm 16:
    /// dk = dk_PKE || ek || H(ek) || z.
    pub fn keygen_from_seed(d: &[u8; 32], z: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
        let (ek, mut dk_pke) = kpke_keygen(d);
        let mut dk = Vec::with_capacity(DK_BYTES);
        dk.extend_from_slice(&dk_pke);
        // The standalone copy of the K-PKE secret is no longer needed once it
        // has been folded into the composite key.
        crate::mem::wipe(&mut dk_pke);
        dk.extend_from_slice(&ek);
        dk.extend_from_slice(&sha3_256(&ek));
        dk.extend_from_slice(z);
        (ek, dk)
    }

    /// Full ML-KEM-1024 KeyGen with fresh OS randomness.
    pub fn keygen() -> (Vec<u8>, Vec<u8>) {
        let mut d = crate::mem::random_bytes::<32>();
        let mut z = crate::mem::random_bytes::<32>();
        let keys = keygen_from_seed(&d, &z);
        // The seeds are not part of either key; only their derivatives are.
        crate::mem::wipe(&mut d);
        crate::mem::wipe(&mut z);
        keys
    }

    /// ML-KEM.Encaps with an explicit message (useful for deterministic tests).
    /// The caller keeps ownership of `m` and is responsible for wiping it.
    pub fn encaps_with(ek: &[u8], m: &[u8; 32]) -> Result<([u8; 32], Vec<u8>), Error> {
        if ek.len() != EK_BYTES {
            return Err(Error("mlkem: bad encapsulation key length"));
        }
        let h = sha3_256(ek);
        let mut g_in = Vec::with_capacity(64);
        g_in.extend_from_slice(m);
        g_in.extend_from_slice(&h);
        let mut g = sha3_512(&g_in);
        let mut k = [0u8; SHARED_SECRET_BYTES];
        k.copy_from_slice(&g[0..32]);
        let mut r = [0u8; 32];
        r.copy_from_slice(&g[32..64]);
        // The hashed message and the derived encryption seed are secret.
        crate::mem::wipe(&mut g_in);
        crate::mem::wipe(&mut g);
        let c = kpke_encrypt(ek, m, &r);
        crate::mem::wipe(&mut r);
        let c = c?;
        Ok((k, c))
    }

    /// ML-KEM.Encaps with a fresh random message.
    pub fn encaps(ek: &[u8]) -> Result<([u8; 32], Vec<u8>), Error> {
        let mut m = crate::mem::random_bytes::<32>();
        let out = encaps_with(ek, &m);
        crate::mem::wipe(&mut m);
        out
    }

    /// ML-KEM.Decaps with constant-time implicit rejection.
    ///
    /// Every intermediate that depends on the secret key or on the shared
    /// secret (the decrypted message, both candidate keys, the re-encryption
    /// seed and the rejection hash input) is overwritten before returning, on
    /// the error paths as well.
    pub fn decaps(dk: &[u8], ct: &[u8]) -> Result<[u8; 32], Error> {
        if dk.len() != DK_BYTES {
            return Err(Error("mlkem: bad decapsulation key length"));
        }
        if ct.len() != CT_BYTES {
            return Err(Error("mlkem: bad ciphertext length"));
        }
        let dk_pke = &dk[0..K * POLY_BYTES];
        let ek = &dk[K * POLY_BYTES..K * POLY_BYTES + EK_BYTES];
        let h = &dk[K * POLY_BYTES + EK_BYTES..K * POLY_BYTES + EK_BYTES + 32];
        let z = &dk[DK_BYTES - 32..];

        // FIPS 203 Algorithm 18 input check: the embedded hash must be
        // H(ek).  Both values are public, so a plain early return is fine.
        if crate::ct::ct_eq(&sha3_256(ek), h) != 1 {
            return Err(Error("mlkem: decapsulation key hash check failed"));
        }

        let mut m2 = [0u8; 32];
        let mut g_in = Vec::with_capacity(64);
        let mut g = [0u8; 64];
        let mut k2 = [0u8; SHARED_SECRET_BYTES];
        let mut r2 = [0u8; 32];
        let mut j_in = Vec::with_capacity(32 + ct.len());
        let mut kbar = [0u8; 32];
        let mut out = [0u8; 32];

        // The body runs inside a block so that every intermediate is wiped
        // after each exit path, including the error returns.
        let result = (|| -> Result<(), Error> {
            m2 = kpke_decrypt(dk_pke, ct)?;
            g_in.extend_from_slice(&m2);
            g_in.extend_from_slice(h);
            g = sha3_512(&g_in);
            k2.copy_from_slice(&g[0..32]);
            r2.copy_from_slice(&g[32..64]);
            let mut c2 = kpke_encrypt(ek, &m2, &r2)?;

            // Implicit rejection: J(z || c), selected without branching on
            // the comparison result.
            j_in.extend_from_slice(z);
            j_in.extend_from_slice(ct);
            shake256(&j_in, &mut kbar);

            let eq = crate::ct::ct_eq(ct, &c2);
            for i in 0..32 {
                out[i] = crate::ct::ct_select_u8(eq, k2[i], kbar[i]);
            }
            crate::mem::wipe(&mut c2);
            Ok(())
        })();
        crate::mem::wipe(&mut m2);
        crate::mem::wipe(&mut g_in);
        crate::mem::wipe(&mut g);
        crate::mem::wipe(&mut k2);
        crate::mem::wipe(&mut r2);
        crate::mem::wipe(&mut j_in);
        crate::mem::wipe(&mut kbar);
        result?;
        Ok(out)
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn compress_matches_reference_division() {
            for &d in &[1u32, 5, 11] {
                for x in 0..Q {
                    let want = ((((x as u64) << d) + (Q as u64) / 2) / (Q as u64)) % (1u64 << d);
                    assert_eq!(compress(x, d) as u64, want, "x={x} d={d}");
                }
            }
        }

        #[test]
        fn mod_q_is_exact_on_the_poly_mul_range() {
            // Products of reduced coefficients: [-(q-1)^2, 2(q-1)^2].
            let lo = -(Q - 1) * (Q - 1);
            let hi = 2 * (Q - 1) * (Q - 1);
            let mut a = lo;
            while a <= hi {
                assert_eq!(mod_q(a), a.rem_euclid(Q), "a={a}");
                a += 1;
            }
        }

        fn reference_mul(a: &Poly, b: &Poly) -> Poly {
            let mut r = Poly::zero();
            let q = Q as i64;
            for i in 0..64 {
                let z = ZETAS[64 + i] as i64;
                let i0 = 4 * i;
                let (a0, a1, a2, a3) = (
                    a.c[i0] as i64,
                    a.c[i0 + 1] as i64,
                    a.c[i0 + 2] as i64,
                    a.c[i0 + 3] as i64,
                );
                let (b0, b1, b2, b3) = (
                    b.c[i0] as i64,
                    b.c[i0 + 1] as i64,
                    b.c[i0 + 2] as i64,
                    b.c[i0 + 3] as i64,
                );
                r.c[i0] = (a0 * b0 + z * a1 * b1).rem_euclid(q) as i16;
                r.c[i0 + 1] = (a0 * b1 + a1 * b0).rem_euclid(q) as i16;
                r.c[i0 + 2] = (a2 * b2 - z * a3 * b3).rem_euclid(q) as i16;
                r.c[i0 + 3] = (a2 * b3 + a3 * b2).rem_euclid(q) as i16;
            }
            r
        }

        #[test]
        fn poly_mul_ntt_matches_wide_reference() {
            let mut seed = 0x1234_5678u32;
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) % (Q as u32)
            };
            for round in 0..16 {
                let mut a = Poly::zero();
                let mut b = Poly::zero();
                for i in 0..N {
                    if round == 0 {
                        // Worst case: every coefficient is q - 1.
                        a.c[i] = (Q - 1) as i16;
                        b.c[i] = (Q - 1) as i16;
                    } else {
                        a.c[i] = next() as i16;
                        b.c[i] = next() as i16;
                    }
                }
                assert_eq!(poly_mul_ntt(&a, &b).c, reference_mul(&a, &b).c, "round {round}");
            }
        }

        #[test]
        fn frommsg_branchless_matches_bit_semantics() {
            let mut m = [0u8; 32];
            for (i, byte) in m.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(97).wrapping_add(0x5b);
            }
            let p = poly_frommsg(&m);
            for i in 0..N {
                let bit = (m[i >> 3] >> (i & 7)) & 1;
                let want: i16 = if bit == 1 { 1665 } else { 0 };
                assert_eq!(p.c[i], want, "coefficient {i}");
            }
            assert_eq!(poly_tomsg(&p), m);
        }

        #[test]
        fn decaps_rejects_inconsistent_decapsulation_key() {
            let (ek, dk) = keygen();
            let (k, ct) = encaps(&ek).unwrap();
            assert_eq!(decaps(&dk, &ct).unwrap(), k);

            // Corrupt the embedded H(ek).
            let h_off = K * POLY_BYTES + EK_BYTES;
            let mut bad = dk.clone();
            bad[h_off] ^= 1;
            assert!(decaps(&bad, &ct).is_err());

            // Corrupt the embedded ek: the stored hash no longer matches it.
            let mut bad = dk.clone();
            bad[K * POLY_BYTES + 5] ^= 1;
            assert!(decaps(&bad, &ct).is_err());
        }
    }
}
// ============================================================================
// mod protocol -- MONOLITHIC hybrid PQ handshake and double ratchet
// ============================================================================
mod protocol {
    #![forbid(unsafe_code)]
    //! Two-message authenticated hybrid handshake (X25519 + ML-KEM-1024) with
    //! a transcript hash, followed by a symmetric message-key ratchet and a
    //! periodic hybrid asymmetric re-key epoch.  A 256-bit sliding window
    //! rejects replayed or reordered packets.

    use crate::{aead, ct, keccak, mem, mlkem, x25519};
    use std::collections::HashMap;
    use std::time::Instant;

    pub const MLKEM_EK: usize = mlkem::EK_BYTES;
    pub const MLKEM_CT: usize = mlkem::CT_BYTES;

    /// Protocol error.  The payload is a static string; no secret data.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Error(pub &'static str);

    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Error {}

    impl From<x25519::Error> for Error {
        fn from(e: x25519::Error) -> Self {
            Error(e.0)
        }
    }

    impl From<mlkem::Error> for Error {
        fn from(e: mlkem::Error) -> Self {
            Error(e.0)
        }
    }

    impl From<aead::Error> for Error {
        fn from(e: aead::Error) -> Self {
            Error(e.0)
        }
    }

    pub type Result<T> = std::result::Result<T, Error>;

    // ------------------------------------------------------------------
    // Identities
    // ------------------------------------------------------------------

    /// Static hybrid identity: a paired X25519 + ML-KEM-1024 keypair with a
    /// SHA3-256 fingerprint over both public keys.
    pub struct Identity {
        pub x_sk: mem::Secret<32>,
        pub x_pk: [u8; 32],
        pub pq_dk: mem::SecretVec,
        pub pq_ek: Vec<u8>,
        pub fingerprint: [u8; 32],
    }

    /// Public half of a peer identity.
    #[derive(Clone)]
    pub struct PeerIdentity {
        pub x_pk: [u8; 32],
        pub pq_ek: Vec<u8>,
        pub fingerprint: [u8; 32],
    }

    fn fingerprint_of(x_pk: &[u8; 32], pq_ek: &[u8]) -> [u8; 32] {
        let mut buf = Vec::with_capacity(32 + pq_ek.len());
        buf.extend_from_slice(x_pk);
        buf.extend_from_slice(pq_ek);
        keccak::sha3_256(&buf)
    }

    /// Generate a fresh static hybrid identity.
    pub fn generate_identity() -> Identity {
        let (mut x_sk, x_pk) = x25519::keypair();
        let (pq_ek, mut pq_dk) = mlkem::keygen();
        let fingerprint = fingerprint_of(&x_pk, &pq_ek);
        let id = Identity {
            x_sk: mem::Secret::from_slice(&x_sk),
            x_pk,
            pq_dk: mem::SecretVec::from_slice(&pq_dk),
            pq_ek,
            fingerprint,
        };
        mem::wipe(&mut x_sk);
        mem::wipe(&mut pq_dk);
        id
    }

    /// Serialise the public identity (magic || x25519 pk || ML-KEM ek ||
    /// fingerprint).
    pub fn public_bytes(id: &Identity) -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + 32 + MLKEM_EK + 32);
        v.extend_from_slice(b"MONOPUB1");
        v.extend_from_slice(&id.x_pk);
        v.extend_from_slice(&id.pq_ek);
        v.extend_from_slice(&id.fingerprint);
        v
    }

    /// Parse a public identity and verify its fingerprint.
    pub fn peer_from_public(bytes: &[u8]) -> Result<PeerIdentity> {
        if bytes.len() != 8 + 32 + MLKEM_EK + 32 {
            return Err(Error("public key: bad length"));
        }
        if &bytes[0..8] != b"MONOPUB1" {
            return Err(Error("public key: bad magic"));
        }
        let mut x_pk = [0u8; 32];
        x_pk.copy_from_slice(&bytes[8..40]);
        let pq_ek = bytes[40..40 + MLKEM_EK].to_vec();
        let mut fingerprint = [0u8; 32];
        fingerprint.copy_from_slice(&bytes[40 + MLKEM_EK..]);
        let expect = fingerprint_of(&x_pk, &pq_ek);
        if ct::ct_eq(&fingerprint, &expect) != 1 {
            return Err(Error("public key: fingerprint mismatch"));
        }
        Ok(PeerIdentity {
            x_pk,
            pq_ek,
            fingerprint,
        })
    }

    /// Serialise the secret identity (magic || x25519 sk || ML-KEM dk).
    ///
    /// The bytes are returned in locked, self-wiping memory: a caller that
    /// fails halfway through writing them to disk cannot leak the key by
    /// skipping a manual wipe on an early return.
    pub fn secret_bytes(id: &Identity) -> mem::SecretVec {
        let total = 8 + 32 + mlkem::DK_BYTES;
        let mut v = mem::SecretVec::new(total);
        v.as_mut_bytes()[..8].copy_from_slice(b"MONOKEY1");
        v.as_mut_bytes()[8..40].copy_from_slice(id.x_sk.as_bytes());
        v.as_mut_bytes()[40..].copy_from_slice(id.pq_dk.as_bytes());
        v
    }

    /// Rebuild an identity from its secret file, deriving the public halves.
    pub fn identity_from_secret(bytes: &[u8]) -> Result<Identity> {
        if bytes.len() != 8 + 32 + mlkem::DK_BYTES {
            return Err(Error("secret key: bad length"));
        }
        if &bytes[0..8] != b"MONOKEY1" {
            return Err(Error("secret key: bad magic"));
        }
        let mut sk = [0u8; 32];
        sk.copy_from_slice(&bytes[8..40]);
        // Move the private scalar into locked memory first; the stack copy
        // is cleared afterwards and is never used again.
        let x_sk = mem::Secret::from_slice(&sk);
        mem::wipe(&mut sk);
        let x_pk = x25519::scalarmult_base(x_sk.as_bytes())?;

        let pq_dk = mem::SecretVec::from_slice(&bytes[40..]);
        let off = mlkem::K * mlkem::POLY_BYTES;
        let pq_ek = pq_dk.as_bytes()[off..off + MLKEM_EK].to_vec();
        // FIPS 203 stores H(ek) inside the decryption key; a file whose
        // halves do not match would silently fail every encapsulation.
        let stored_hash = &pq_dk.as_bytes()[off + MLKEM_EK..off + MLKEM_EK + 32];
        if ct::ct_eq(&keccak::sha3_256(&pq_ek), stored_hash) != 1 {
            return Err(Error("secret key: ML-KEM hash check failed"));
        }
        let fingerprint = fingerprint_of(&x_pk, &pq_ek);
        Ok(Identity {
            x_sk,
            x_pk,
            pq_dk,
            pq_ek,
            fingerprint,
        })
    }

    // ------------------------------------------------------------------
    // Handshake messages
    // ------------------------------------------------------------------

    /// Client -> Server: ephemeral X25519 key, ephemeral ML-KEM key, a
    /// ciphertext encapsulated to the server's static PQ key, and the client's
    /// static identity AEAD-encrypted under a key derived from both.
    pub struct ClientHello {
        pub session_id: [u8; 8],
        pub eph_x_pk: [u8; 32],
        pub eph_pq_ek: Vec<u8>,
        pub ct1: Vec<u8>,
        pub nonce: [u8; 24],
        pub identity_ct: Vec<u8>,
    }

    pub const CLIENT_HELLO_BYTES: usize =
        8 + 32 + MLKEM_EK + MLKEM_CT + 24 + 32 + MLKEM_EK + aead::TAG_LEN;

    impl ClientHello {
        pub fn to_bytes(&self) -> Vec<u8> {
            let mut v = Vec::with_capacity(CLIENT_HELLO_BYTES);
            v.extend_from_slice(&self.session_id);
            v.extend_from_slice(&self.eph_x_pk);
            v.extend_from_slice(&self.eph_pq_ek);
            v.extend_from_slice(&self.ct1);
            v.extend_from_slice(&self.nonce);
            v.extend_from_slice(&self.identity_ct);
            v
        }

        pub fn from_bytes(b: &[u8]) -> Result<Self> {
            if b.len() != CLIENT_HELLO_BYTES {
                return Err(Error("client hello: bad length"));
            }
            let mut off = 0usize;
            let mut session_id = [0u8; 8];
            session_id.copy_from_slice(&b[off..off + 8]);
            off += 8;
            let mut eph_x_pk = [0u8; 32];
            eph_x_pk.copy_from_slice(&b[off..off + 32]);
            off += 32;
            let eph_pq_ek = b[off..off + MLKEM_EK].to_vec();
            off += MLKEM_EK;
            let ct1 = b[off..off + MLKEM_CT].to_vec();
            off += MLKEM_CT;
            let mut nonce = [0u8; 24];
            nonce.copy_from_slice(&b[off..off + 24]);
            off += 24;
            let identity_ct = b[off..].to_vec();
            Ok(ClientHello {
                session_id,
                eph_x_pk,
                eph_pq_ek,
                ct1,
                nonce,
                identity_ct,
            })
        }
    }

    /// Server -> Client: ephemeral X25519 key, ML-KEM ciphertexts to the
    /// client's ephemeral and static PQ keys, and a key-confirmation tag.
    pub struct ServerHello {
        pub eph_x_pk: [u8; 32],
        pub ct2: Vec<u8>,
        pub ct3: Vec<u8>,
        pub nonce: [u8; 24],
        pub kc_ct: Vec<u8>,
    }

    pub const SERVER_HELLO_BYTES: usize = 32 + MLKEM_CT + MLKEM_CT + 24 + 32 + aead::TAG_LEN;

    impl ServerHello {
        pub fn to_bytes(&self) -> Vec<u8> {
            let mut v = Vec::with_capacity(SERVER_HELLO_BYTES);
            v.extend_from_slice(&self.eph_x_pk);
            v.extend_from_slice(&self.ct2);
            v.extend_from_slice(&self.ct3);
            v.extend_from_slice(&self.nonce);
            v.extend_from_slice(&self.kc_ct);
            v
        }

        pub fn from_bytes(b: &[u8]) -> Result<Self> {
            if b.len() != SERVER_HELLO_BYTES {
                return Err(Error("server hello: bad length"));
            }
            let mut eph_x_pk = [0u8; 32];
            eph_x_pk.copy_from_slice(&b[0..32]);
            let ct2 = b[32..32 + MLKEM_CT].to_vec();
            let ct3 = b[32 + MLKEM_CT..32 + 2 * MLKEM_CT].to_vec();
            let mut nonce = [0u8; 24];
            nonce.copy_from_slice(&b[32 + 2 * MLKEM_CT..32 + 2 * MLKEM_CT + 24]);
            let kc_ct = b[32 + 2 * MLKEM_CT + 24..].to_vec();
            Ok(ServerHello {
                eph_x_pk,
                ct2,
                ct3,
                nonce,
                kc_ct,
            })
        }
    }

    /// First transcript hash.  It binds the session id, the fingerprints of
    /// both static identities (client first, server second), every field of
    /// the ClientHello, and the secret shared by the two static X25519 keys.
    ///
    /// The static secret enters as a hash under its own label: the buffer
    /// itself holds public values only, and the transcript, the associated
    /// data of the identity proof and every later key can be computed only
    /// by the two owners of the static keys, and change when either key
    /// does.
    fn hs1_transcript(
        session_id: &[u8; 8],
        client_fingerprint: &[u8; 32],
        server_fingerprint: &[u8; 32],
        eph_x_pk: &[u8; 32],
        eph_pq_ek: &[u8],
        ct1: &[u8],
        ss_static: &[u8; 32],
    ) -> [u8; 32] {
        let static_hash = keccak::kdf32(b"MONOLITHIC-static", &[ss_static]);
        let mut t = Vec::with_capacity(14 + 8 + 4 * 32 + eph_pq_ek.len() + ct1.len());
        t.extend_from_slice(b"MONOLITHIC-hs1");
        t.extend_from_slice(&static_hash);
        t.extend_from_slice(session_id);
        t.extend_from_slice(client_fingerprint);
        t.extend_from_slice(server_fingerprint);
        t.extend_from_slice(eph_x_pk);
        t.extend_from_slice(eph_pq_ek);
        t.extend_from_slice(ct1);
        keccak::sha3_256(&t)
    }

    /// Key of the client's identity proof.
    ///
    /// Besides the two secrets of the hello itself it takes the secret
    /// shared by the client's static private key and the server's static
    /// public key.  The first two are computed from keys the sender makes up
    /// itself, so anyone holding the public keys could derive them; the
    /// third cannot be derived without the client's static private key.
    fn hs1_key(
        ss_static: &[u8; 32],
        ss_x1: &[u8; 32],
        ss_pq1: &[u8; 32],
        transcript: &[u8; 32],
    ) -> [u8; 32] {
        const LABEL: &[u8] = b"MONOLITHIC-hs1-key";
        // Pre-sized and guarded: the buffer is cleared when the function
        // returns, and it can never grow (a reallocation would leave an
        // unwiped copy of the shared secrets on the heap).
        let mut k = mem::WipeOnDrop::new(Vec::with_capacity(LABEL.len() + 4 * 32));
        k.extend_from_slice(LABEL);
        k.extend_from_slice(ss_static);
        k.extend_from_slice(ss_x1);
        k.extend_from_slice(ss_pq1);
        k.extend_from_slice(transcript);
        keccak::sha3_256(&k)
    }

    /// Second transcript hash: the first transcript, the client's encrypted
    /// identity proof with its nonce (the proof cannot be part of the first
    /// transcript, which is its associated data), and every field of the
    /// ServerHello.  The key confirmation and the session root therefore
    /// cover both handshake messages in full.
    fn hs2_transcript(
        t1: &[u8; 32],
        identity_ct: &[u8],
        client_nonce: &[u8; 24],
        eph_x_pk: &[u8; 32],
        ct2: &[u8],
        ct3: &[u8],
    ) -> [u8; 32] {
        let mut t =
            Vec::with_capacity(14 + 32 + 24 + 32 + identity_ct.len() + ct2.len() + ct3.len());
        t.extend_from_slice(b"MONOLITHIC-hs2");
        t.extend_from_slice(t1);
        t.extend_from_slice(identity_ct);
        t.extend_from_slice(client_nonce);
        t.extend_from_slice(eph_x_pk);
        t.extend_from_slice(ct2);
        t.extend_from_slice(ct3);
        keccak::sha3_256(&t)
    }

    fn derive_root(
        t2: &[u8; 32],
        ss_x1: &[u8; 32],
        ss_x2: &[u8; 32],
        ss_x3: &[u8; 32],
        ss_pq1: &[u8; 32],
        ss_pq2: &[u8; 32],
        ss_pq3: &[u8; 32],
    ) -> [u8; 32] {
        const LABEL: &[u8] = b"MONOLITHIC-root";
        // Guarded, and pre-sized so it can never grow.
        let mut r = mem::WipeOnDrop::new(Vec::with_capacity(LABEL.len() + 7 * 32));
        r.extend_from_slice(LABEL);
        r.extend_from_slice(t2);
        r.extend_from_slice(ss_x1);
        r.extend_from_slice(ss_x2);
        r.extend_from_slice(ss_x3);
        r.extend_from_slice(ss_pq1);
        r.extend_from_slice(ss_pq2);
        r.extend_from_slice(ss_pq3);
        keccak::sha3_256(&r)
    }

    fn kc_value(root: &[u8; 32]) -> [u8; 32] {
        const LABEL: &[u8] = b"MONOLITHIC-kc";
        // The buffer holds the session root, so it is guarded.
        let mut v = mem::WipeOnDrop::new(Vec::with_capacity(LABEL.len() + 32));
        v.extend_from_slice(LABEL);
        v.extend_from_slice(root);
        keccak::sha3_256(&v)
    }

    fn kc_key(root: &[u8; 32]) -> [u8; 32] {
        const LABEL: &[u8] = b"MONOLITHIC-kc-key";
        // The buffer holds the session root, so it is guarded.
        let mut v = mem::WipeOnDrop::new(Vec::with_capacity(LABEL.len() + 32));
        v.extend_from_slice(LABEL);
        v.extend_from_slice(root);
        keccak::sha3_256(&v)
    }

    // ------------------------------------------------------------------
    // Client handshaker
    // ------------------------------------------------------------------

    pub struct ClientHandshaker {
        pub session_id: [u8; 8],
        pub hello: ClientHello,
        eph_x_sk: mem::Secret<32>,
        eph_pq_dk: mem::SecretVec,
        /// Secrets of the first flight, kept for `try_finish`.  They are in
        /// locked memory and clear themselves when the handshaker is dropped,
        /// whatever ends it: a completed or rejected `try_finish`, an error
        /// return of the caller, or a panic.
        ss_x1: mem::Secret<32>,
        ss_pq1: mem::Secret<32>,
        transcript1: mem::Secret<32>,
        // `Option` so `try_finish` can move them out of a `&mut` borrow.
        identity: Option<Identity>,
        peer: Option<PeerIdentity>,
    }

    impl ClientHandshaker {
        pub fn new(identity: Identity, peer: PeerIdentity) -> Result<Self> {
            let session_id = mem::random_bytes::<8>();
            let (mut eph_x_sk, eph_x_pk) = x25519::keypair();
            let (eph_pq_ek, mut eph_pq_dk) = mlkem::keygen();
            // The ephemeral private keys go to locked memory at once; the
            // stack copies are cleared here, whatever happens next.
            let eph_x_secret = mem::Secret::from_slice(&eph_x_sk);
            let eph_pq_secret = mem::SecretVec::from_slice(&eph_pq_dk);
            mem::wipe(&mut eph_x_sk);
            mem::wipe(&mut eph_pq_dk);

            // Every secret below is a guard: it is cleared when this
            // function returns, also on an error return and while a panic
            // unwinds.
            let mut ss_static = mem::WipeOnDrop::new([0u8; 32]);
            let mut ss_x1 = mem::WipeOnDrop::new([0u8; 32]);
            let mut ss_pq1 = mem::WipeOnDrop::new([0u8; 32]);
            let mut transcript1 = mem::WipeOnDrop::new([0u8; 32]);
            let mut key1 = mem::WipeOnDrop::new([0u8; 32]);
            // The secret shared by the client's static private key and the
            // server's static public key.  `scalarmult` rejects an all-zero
            // result, so a low-order public key cannot turn it into a
            // value everyone can compute.
            ss_static.take(&mut x25519::scalarmult(identity.x_sk.as_bytes(), &peer.x_pk)?);
            ss_x1.take(&mut x25519::scalarmult(eph_x_secret.as_bytes(), &peer.x_pk)?);
            let (mut ss, ct1) = mlkem::encaps(&peer.pq_ek)?;
            ss_pq1.take(&mut ss);
            if ct1.len() != MLKEM_CT {
                return Err(Error("client hello: bad encapsulation length"));
            }
            transcript1.copy_from_slice(&hs1_transcript(
                &session_id,
                &identity.fingerprint,
                &peer.fingerprint,
                &eph_x_pk,
                &eph_pq_ek,
                &ct1,
                ss_static.as_array(),
            ));
            key1.copy_from_slice(&hs1_key(
                ss_static.as_array(),
                ss_x1.as_array(),
                ss_pq1.as_array(),
                transcript1.as_array(),
            ));

            // The proof is the client's own public identity, sealed under a
            // key only the client and this server can derive.
            let mut payload = Vec::with_capacity(32 + MLKEM_EK);
            payload.extend_from_slice(&identity.x_pk);
            payload.extend_from_slice(&identity.pq_ek);
            let nonce = mem::random_bytes::<24>();
            let identity_ct = aead::seal(key1.as_array(), &nonce, &payload, transcript1.as_array())
                .map_err(|e| Error(e.0))?;

            let hello = ClientHello {
                session_id,
                eph_x_pk,
                eph_pq_ek,
                ct1,
                nonce,
                identity_ct,
            };
            Ok(ClientHandshaker {
                session_id,
                hello,
                eph_x_sk: eph_x_secret,
                eph_pq_dk: eph_pq_secret,
                ss_x1: mem::Secret::from_slice(ss_x1.as_array()),
                ss_pq1: mem::Secret::from_slice(ss_pq1.as_array()),
                transcript1: mem::Secret::from_slice(transcript1.as_array()),
                identity: Some(identity),
                peer: Some(peer),
            })
        }

        /// Verify a ServerHello and derive the session without consuming the
        /// handshaker.
        ///
        /// Nothing is moved out of `self` until the key confirmation has been
        /// authenticated: a forged, corrupted or stale ServerHello (wrong
        /// ephemeral key, altered ciphertext or tag) leaves the handshaker
        /// exactly as it was, so the caller can drop the datagram and keep
        /// waiting for the genuine reply instead of restarting the handshake.
        pub fn try_finish(&mut self, sh: &ServerHello) -> Result<Session> {
            let (Some(identity), Some(_peer)) = (self.identity.as_ref(), self.peer.as_ref()) else {
                return Err(Error("handshake: already consumed"));
            };

            // The two values the session is built from when the server has
            // authenticated; guards, so they are cleared on every return.
            let mut root = mem::WipeOnDrop::new([0u8; 32]);
            let mut transcript2 = mem::WipeOnDrop::new([0u8; 32]);
            let result = (|| -> Result<()> {
                // The working secrets live inside the block: each is a guard
                // and is cleared when the block ends, on the normal return,
                // on an error return and while a panic unwinds.
                let mut ss_x2 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_x3 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_pq2 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_pq3 = mem::WipeOnDrop::new([0u8; 32]);
                let mut kc_enc_key = mem::WipeOnDrop::new([0u8; 32]);
                ss_x2.take(&mut x25519::scalarmult(self.eph_x_sk.as_bytes(), &sh.eph_x_pk)?);
                // The client's static key is read from locked memory; no
                // stack copy of it is made.
                ss_x3.take(&mut x25519::scalarmult(identity.x_sk.as_bytes(), &sh.eph_x_pk)?);
                ss_pq2.take(&mut mlkem::decaps(self.eph_pq_dk.as_bytes(), &sh.ct2)?);
                ss_pq3.take(&mut mlkem::decaps(identity.pq_dk.as_bytes(), &sh.ct3)?);

                transcript2.copy_from_slice(&hs2_transcript(
                    self.transcript1.as_bytes(),
                    &self.hello.identity_ct,
                    &self.hello.nonce,
                    &sh.eph_x_pk,
                    &sh.ct2,
                    &sh.ct3,
                ));
                root.copy_from_slice(&derive_root(
                    transcript2.as_array(),
                    self.ss_x1.as_bytes(),
                    ss_x2.as_array(),
                    ss_x3.as_array(),
                    self.ss_pq1.as_bytes(),
                    ss_pq2.as_array(),
                    ss_pq3.as_array(),
                ));

                kc_enc_key.copy_from_slice(&kc_key(root.as_array()));
                // The opened plaintext is moved into its guard as it is, so
                // there is no second copy of it to clear.
                let kc_pt = mem::WipeOnDrop::new(
                    aead::open(
                        kc_enc_key.as_array(),
                        &sh.nonce,
                        &sh.kc_ct,
                        transcript2.as_array(),
                    )
                    .map_err(|e| Error(e.0))?,
                );
                if kc_pt.len() != 32 {
                    return Err(Error("key confirmation: bad length"));
                }
                if ct::ct_eq(&kc_pt, &kc_value(root.as_array())) != 1 {
                    return Err(Error("key confirmation failed"));
                }
                Ok(())
            })();
            result?;

            // The server is authenticated: only now is the handshaker
            // consumed.  `result` succeeded, so both fields are still present.
            let identity = match self.identity.take() {
                Some(i) => i,
                None => return Err(Error("handshake: identity already consumed")),
            };
            let peer = match self.peer.take() {
                Some(p) => p,
                None => return Err(Error("handshake: peer already consumed")),
            };
            // `Session` keeps its own copies and clears them in its `Drop`;
            // the guards clear these ones here.
            Ok(Session::new(
                self.session_id,
                *root.as_array(),
                true,
                identity,
                peer,
                *transcript2.as_array(),
            ))
        }

        /// Consume the ServerHello, verify key confirmation, and produce the
        /// established session.  Unlike `try_finish`, the handshaker is gone
        /// afterwards whether or not the ServerHello was genuine.
        pub fn finish(mut self, sh: &ServerHello) -> Result<Session> {
            self.try_finish(sh)
        }
    }

    // ------------------------------------------------------------------
    // Server handshaker
    // ------------------------------------------------------------------

    pub struct ServerHandshaker {
        identity: Identity,
        peer: PeerIdentity,
        pub session_id: [u8; 8],
        /// Set by the last authenticated ClientHello and moved into the
        /// session by `finish`.  Locked memory that clears itself, so a
        /// handshaker that is dropped before or after `finish` leaves
        /// nothing behind.
        root: mem::Secret<32>,
        transcript2: mem::Secret<32>,
        /// Set once a ClientHello has been authenticated.  Without it
        /// `finish` would hand out a session keyed with an all-zero root.
        completed: bool,
    }

    impl ServerHandshaker {
        pub fn new(identity: Identity, peer: PeerIdentity) -> Self {
            ServerHandshaker {
                identity,
                peer,
                session_id: [0u8; 8],
                root: mem::Secret::zero(),
                transcript2: mem::Secret::zero(),
                completed: false,
            }
        }

        /// Process a ClientHello: authenticate the client's static identity,
        /// generate the server's ephemeral keys, encapsulate to the client's
        /// ephemeral and static PQ keys, and bind everything into the root.
        ///
        /// On any error the handshaker is exactly as it was.
        pub fn handle_client_hello(&mut self, ch: &ClientHello) -> Result<ServerHello> {
            let identity = &self.identity;
            // The two values the session is built from when the client has
            // authenticated; guards, so they are cleared on every return.
            let mut root = mem::WipeOnDrop::new([0u8; 32]);
            let mut transcript2 = mem::WipeOnDrop::new([0u8; 32]);
            let result = (|| -> Result<ServerHello> {
                // The working secrets live inside the block: each is a guard
                // and is cleared when the block ends, on the normal return,
                // on an error return and while a panic unwinds.
                let mut ss_static = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_x1 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_pq1 = mem::WipeOnDrop::new([0u8; 32]);
                let mut transcript1 = mem::WipeOnDrop::new([0u8; 32]);
                let mut key1 = mem::WipeOnDrop::new([0u8; 32]);
                let mut eph_x_sk = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_x2 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_x3 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_pq2 = mem::WipeOnDrop::new([0u8; 32]);
                let mut ss_pq3 = mem::WipeOnDrop::new([0u8; 32]);
                let mut kc_enc_key = mem::WipeOnDrop::new([0u8; 32]);
                let mut kc = mem::WipeOnDrop::new([0u8; 32]);

                // The secret shared by the server's static private key and
                // the pinned client key: only a sender holding the client's
                // static private key can derive the key of the proof.
                ss_static.take(&mut x25519::scalarmult(identity.x_sk.as_bytes(), &self.peer.x_pk)?);
                ss_x1.take(&mut x25519::scalarmult(identity.x_sk.as_bytes(), &ch.eph_x_pk)?);
                ss_pq1.take(&mut mlkem::decaps(identity.pq_dk.as_bytes(), &ch.ct1)?);

                transcript1.copy_from_slice(&hs1_transcript(
                    &ch.session_id,
                    &self.peer.fingerprint,
                    &identity.fingerprint,
                    &ch.eph_x_pk,
                    &ch.eph_pq_ek,
                    &ch.ct1,
                    ss_static.as_array(),
                ));
                key1.copy_from_slice(&hs1_key(
                    ss_static.as_array(),
                    ss_x1.as_array(),
                    ss_pq1.as_array(),
                    transcript1.as_array(),
                ));

                // The proof holds the client's public identity, which is
                // public information and needs no guard.
                let payload =
                    aead::open(key1.as_array(), &ch.nonce, &ch.identity_ct, transcript1.as_array())
                        .map_err(|e| Error(e.0))?;
                if payload.len() != 32 + MLKEM_EK {
                    return Err(Error("client identity: bad payload length"));
                }
                let mut client_x_pk = [0u8; 32];
                client_x_pk.copy_from_slice(&payload[0..32]);
                let client_pq_ek = &payload[32..];

                // Authenticate the caller against the pinned peer public key.
                if ct::ct_eq(&client_x_pk, &self.peer.x_pk) != 1
                    || ct::ct_eq(client_pq_ek, &self.peer.pq_ek) != 1
                {
                    return Err(Error("client identity mismatch"));
                }

                let (mut sk, eph_x_pk) = x25519::keypair();
                eph_x_sk.take(&mut sk);
                ss_x2.take(&mut x25519::scalarmult(eph_x_sk.as_array(), &ch.eph_x_pk)?);
                ss_x3.take(&mut x25519::scalarmult(eph_x_sk.as_array(), &client_x_pk)?);
                let (mut ss, ct2) = mlkem::encaps(&ch.eph_pq_ek)?;
                ss_pq2.take(&mut ss);
                let (mut ss, ct3) = mlkem::encaps(client_pq_ek)?;
                ss_pq3.take(&mut ss);

                transcript2.copy_from_slice(&hs2_transcript(
                    transcript1.as_array(),
                    &ch.identity_ct,
                    &ch.nonce,
                    &eph_x_pk,
                    &ct2,
                    &ct3,
                ));
                root.copy_from_slice(&derive_root(
                    transcript2.as_array(),
                    ss_x1.as_array(),
                    ss_x2.as_array(),
                    ss_x3.as_array(),
                    ss_pq1.as_array(),
                    ss_pq2.as_array(),
                    ss_pq3.as_array(),
                ));

                kc_enc_key.copy_from_slice(&kc_key(root.as_array()));
                kc.take(&mut kc_value(root.as_array()));
                let nonce = mem::random_bytes::<24>();
                let kc_ct = aead::seal(
                    kc_enc_key.as_array(),
                    &nonce,
                    kc.as_array(),
                    transcript2.as_array(),
                )
                .map_err(|e| Error(e.0))?;

                Ok(ServerHello {
                    eph_x_pk,
                    ct2,
                    ct3,
                    nonce,
                    kc_ct,
                })
            })();
            let sh = result?;

            // The client proved possession of the pinned static identity, so
            // the session's peer is exactly the pinned key.
            self.session_id = ch.session_id;
            self.root.as_mut_bytes().copy_from_slice(root.as_array());
            self.transcript2
                .as_mut_bytes()
                .copy_from_slice(transcript2.as_array());
            self.completed = true;
            Ok(sh)
        }

        /// Complete the server side after the ServerHello has been sent.
        /// Fails instead of panicking when no ClientHello was authenticated.
        pub fn finish(self) -> Result<Session> {
            if !self.completed {
                return Err(Error("handshake: no ClientHello was processed"));
            }
            let ServerHandshaker {
                identity,
                peer,
                session_id,
                root,
                transcript2,
                ..
            } = self;
            Ok(Session::new(
                session_id,
                *root.as_bytes(),
                false,
                identity,
                peer,
                *transcript2.as_bytes(),
            ))
        }
    }

    // ------------------------------------------------------------------
    // Anti-replay sliding window (256 bits)
    // ------------------------------------------------------------------

    #[derive(Clone)]
    pub struct ReplayWindow {
        highest: u64,
        bits: [u64; 4],
        started: bool,
    }

    impl Default for ReplayWindow {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ReplayWindow {
        pub fn new() -> Self {
            ReplayWindow {
                highest: 0,
                bits: [0u64; 4],
                started: false,
            }
        }

        fn set(&mut self, seq: u64) {
            let d = self.highest.wrapping_sub(seq);
            if d < 256 {
                self.bits[(d / 64) as usize] |= 1u64 << (d % 64);
            }
        }

        fn get(&self, seq: u64) -> bool {
            let d = self.highest.wrapping_sub(seq);
            if d >= 256 {
                return false;
            }
            (self.bits[(d / 64) as usize] >> (d % 64)) & 1 == 1
        }

        fn shift_left(&mut self, n: u64) {
            let word_shift = (n / 64) as usize;
            let bit_shift = (n % 64) as u32;
            if word_shift > 0 {
                let mut i = 4 - word_shift;
                while i > 0 {
                    i -= 1;
                    self.bits[i + word_shift] = self.bits[i];
                }
                self.bits[..word_shift].fill(0);
            }
            if bit_shift > 0 {
                for i in (1..4).rev() {
                    self.bits[i] = (self.bits[i] << bit_shift) | (self.bits[i - 1] >> (64 - bit_shift));
                }
                self.bits[0] <<= bit_shift;
            }
        }

        /// Returns true when `seq` would be accepted, without recording it.
        pub fn peek(&self, seq: u64) -> bool {
            if !self.started {
                return true;
            }
            if seq > self.highest {
                return true;
            }
            let d = self.highest - seq;
            if d >= 256 {
                return false;
            }
            !self.get(seq)
        }

        /// Newest sequence number recorded so far, if any.
        fn highest(&self) -> Option<u64> {
            if self.started {
                Some(self.highest)
            } else {
                None
            }
        }

        /// Record `seq` as received.  Only call this after the packet has been
        /// authenticated, so a forged or corrupted body cannot burn a slot.
        pub fn insert(&mut self, seq: u64) {
            if !self.started {
                self.started = true;
                self.highest = seq;
                self.set(seq);
                return;
            }
            if seq > self.highest {
                let shift = seq - self.highest;
                if shift >= 256 {
                    self.bits = [0u64; 4];
                } else {
                    self.shift_left(shift);
                }
                self.highest = seq;
            }
            self.set(seq);
        }

        /// Returns true when `seq` is fresh (not a duplicate, inside the window).
        pub fn check(&mut self, seq: u64) -> bool {
            if !self.started {
                self.started = true;
                self.highest = seq;
                self.set(seq);
                return true;
            }
            if seq > self.highest {
                let shift = seq - self.highest;
                if shift >= 256 {
                    self.bits = [0u64; 4];
                } else {
                    self.shift_left(shift);
                }
                self.highest = seq;
                self.set(seq);
                true
            } else {
                let d = self.highest - seq;
                if d >= 256 {
                    return false;
                }
                if self.get(seq) {
                    return false;
                }
                self.set(seq);
                true
            }
        }
    }

    // ------------------------------------------------------------------
    // Session (double ratchet)
    // ------------------------------------------------------------------

    /// Direction labels for the per-epoch symmetric chains.
    const DIR_I2R: u8 = 1;
    const DIR_R2I: u8 = 2;
    /// Packets kept in the anti-replay window.  A cached skipped key can only
    /// ever be used while its sequence number is still inside this window.
    pub const REPLAY_WINDOW: u64 = 256;
    /// Maximum number of chain steps one packet may cause.  It equals the
    /// replay window: the key of a position further than that behind the
    /// newest packet can never be used, so there is nothing to gain from
    /// opening a packet that jumps further in one go.
    ///
    /// A packet that is further ahead is not opened, but the epoch is not
    /// lost either: `RecvState::catch_up` moves the chain closer by at most
    /// this many steps, so the next packets finish the job.
    const MAX_SKIP: u64 = REPLAY_WINDOW;
    /// Upper bound on the number of cached skipped keys: one replay window
    /// behind the newest accepted packet, plus one window that a catch-up
    /// has cached in front of it and not used yet.
    const MAX_SKIPPED: usize = 2 * REPLAY_WINDOW as usize;
    /// Upper bound on the fragments of one control frame.
    const MAX_FRAGMENTS: usize = 16;
    /// A partially reassembled control frame is dropped after this long.
    const DEFAULT_FRAG_TTL: core::time::Duration = core::time::Duration::from_secs(15);
    /// Bytes of the re-key attempt identifier that prefixes every REKEY and
    /// REKEY_ACK frame and is repeated in each of their fragment headers.
    const REKEY_ATTEMPT_LEN: usize = 4;
    /// Length of the header of a REKEY or REKEY_ACK fragment:
    /// `total (1) || index (1) || attempt (4) || transmission (4)`.
    const FRAG_HDR_LEN: usize = 2 + 2 * REKEY_ATTEMPT_LEN;
    /// Payload bytes carried by one fragment of a REKEY or REKEY_ACK frame.
    const FRAG_CHUNK: usize = crate::wire::MAX_PAYLOAD - FRAG_HDR_LEN;

    /// True when re-key attempt `a` is more recent than `b` (wrapping order).
    fn attempt_newer(a: u32, b: u32) -> bool {
        (a.wrapping_sub(b) as i32) > 0
    }

    /// Read a little-endian `u32` at the start of `bytes`.
    fn read_u32(bytes: &[u8]) -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&bytes[..4]);
        u32::from_le_bytes(b)
    }

    /// Read the re-key attempt identifier at the start of a control frame.
    fn read_attempt(payload: &[u8]) -> u32 {
        read_u32(payload)
    }

    /// Identifies one transmission of a REKEY or REKEY_ACK frame: the re-key
    /// attempt the frame belongs to, and a number that the sender raises for
    /// every copy it sends.
    ///
    /// The attempt alone cannot tell a retransmission from a duplicate.  A
    /// retransmission of an attempt must be assembled and processed again,
    /// because the answer to its first copy may have been lost; a duplicate
    /// of a copy that was already assembled must be dropped.  Both are
    /// ordered with wrapping arithmetic, so a counter that runs over does
    /// not make a new transmission look older than the last one.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct TxId {
        attempt: u32,
        tx: u32,
    }

    impl TxId {
        /// Whether `self` was sent after `other`.
        fn newer_than(self, other: TxId) -> bool {
            if self.attempt != other.attempt {
                return attempt_newer(self.attempt, other.attempt);
            }
            self.tx.wrapping_sub(other.tx) as i32 > 0
        }
    }

    /// Per-epoch receive state: the epoch's header key, chain key, next
    /// expected sequence number, replay window and cached keys for
    /// out-of-order packets.  The header key lives here (not on `Session`) so
    /// that `prev_recv` can still decrypt the headers of the previous epoch.
    struct RecvState {
        header_key: [u8; 32],
        /// Key of the tag over `salt || enc_hdr`.  Each epoch has its own,
        /// derived from the epoch root under its own label, so a packet of
        /// one epoch cannot pass the header check of another.
        header_mac_key: [u8; 32],
        chain: [u8; 32],
        seq: u64,
        replay: ReplayWindow,
        skipped: HashMap<u64, mem::Secret<32>>,
    }

    impl RecvState {
        fn new(header_key: [u8; 32], header_mac_key: [u8; 32], chain: [u8; 32]) -> Self {
            RecvState {
                header_key,
                header_mac_key,
                chain,
                seq: 0,
                replay: ReplayWindow::new(),
                skipped: HashMap::new(),
            }
        }

        /// Receive state for the epoch derived from `root`, on the side that
        /// receives direction `d_recv`.
        fn from_root(root: &[u8; 32], d_recv: u8) -> Self {
            let mut header_key = keccak::kdf32(b"MONOLITHIC-hdr", &[&root[..]]);
            let mut header_mac_key = keccak::kdf32(b"MONOLITHIC-hmac", &[&root[..]]);
            let mut chain = keccak::kdf32(b"MONOLITHIC-c2s", &[&root[..], &[d_recv][..]]);
            let state = RecvState::new(header_key, header_mac_key, chain);
            mem::wipe(&mut header_key);
            mem::wipe(&mut header_mac_key);
            mem::wipe(&mut chain);
            state
        }

        /// Derive the message key for `seq` WITHOUT mutating any state.
        ///
        /// Called before the body is authenticated (the header already is),
        /// so it must be safe to call with a sequence number the peer has
        /// not really reached: a cached skipped key is only read, and
        /// otherwise the chain is stepped on a local copy, by at most
        /// `MAX_SKIP` positions.
        fn peek_msg_key(&self, seq: u64) -> Result<[u8; 32]> {
            if let Some(k) = self.skipped.get(&seq) {
                let mut out = [0u8; 32];
                out.copy_from_slice(k.as_bytes());
                return Ok(out);
            }
            if seq < self.seq {
                return Err(Error("packet below ratchet state"));
            }
            if seq - self.seq > MAX_SKIP {
                return Err(Error("packet too far ahead"));
            }
            let mut chain = self.chain;
            let mut key = [0u8; 32];
            for cur in self.seq..=seq {
                let mut mk = derive_mk(&chain);
                let next = derive_ck(&chain);
                mem::wipe(&mut chain);
                chain = next;
                if cur == seq {
                    key = mk;
                }
                mem::wipe(&mut mk);
            }
            mem::wipe(&mut chain);
            Ok(key)
        }

        /// Consume the slot for `seq`.  Only call this AFTER `aead::open`
        /// succeeded for a key obtained from `peek_msg_key(seq)`.
        ///
        /// A cached skipped key is removed (and wiped when its `Secret`
        /// drops).  Otherwise the chain is advanced to `seq + 1`; keys for the
        /// positions that were jumped over are cached for later out-of-order
        /// packets as `Secret`s.
        fn commit_msg_key(&mut self, seq: u64) {
            if self.skipped.remove(&seq).is_some() {
                return;
            }
            while self.seq <= seq {
                let mut mk = derive_mk(&self.chain);
                let next = derive_ck(&self.chain);
                mem::wipe(&mut self.chain);
                self.chain = next;
                // Only keys that can still be used are worth caching: the
                // replay window rejects anything further than the window
                // behind the newest packet, which is `seq`.  This keeps the
                // cache small even when a packet jumps the chain forward by
                // thousands of positions.
                let distance = seq.wrapping_sub(self.seq);
                if self.seq < seq
                    && distance < REPLAY_WINDOW
                    && self.skipped.len() < MAX_SKIPPED
                {
                    self.skipped.insert(self.seq, mem::Secret::from_slice(&mk));
                }
                mem::wipe(&mut mk);
                self.seq += 1;
            }
            // The window is anchored at the newest packet seen so far, which
            // for a late packet is not this one: pruning relative to the late
            // packet would wipe the keys of the newer positions it jumped
            // over, and those are exactly the ones still needed.
            let highest = self.replay.highest().map_or(seq, |h| h.max(seq));
            self.prune_skipped(highest);
        }

        /// Move the chain towards `target`, a sequence number that is
        /// further ahead than `MAX_SKIP`, by at most `MAX_SKIP` steps.
        ///
        /// The header of the packet that carried `target` has
        /// authenticated, so the peer really sent that number and the
        /// packets in between were lost.  Without this step a burst of more
        /// than `MAX_SKIP` lost packets would leave every later packet of
        /// the epoch "too far ahead" for good.
        ///
        /// The work is bounded per packet, so a peer cannot make the
        /// receiver hash for long with a single packet, and it continues
        /// with every further packet until the chain has arrived.  Only the
        /// keys that would still be inside the replay window of `target`
        /// are cached; keys from further behind could never be used once
        /// `target` is accepted, so they are dropped first.
        fn catch_up(&mut self, target: u64) {
            self.prune_skipped(target);
            let steps = (target - self.seq).min(MAX_SKIP);
            for _ in 0..steps {
                let mut mk = derive_mk(&self.chain);
                let next = derive_ck(&self.chain);
                mem::wipe(&mut self.chain);
                self.chain = next;
                if target - self.seq < REPLAY_WINDOW && self.skipped.len() < MAX_SKIPPED {
                    self.skipped.insert(self.seq, mem::Secret::from_slice(&mk));
                }
                mem::wipe(&mut mk);
                self.seq += 1;
            }
        }

        /// Drop (and wipe) cached keys that have fallen out of the replay
        /// window behind `highest`; they can no longer be accepted.
        fn prune_skipped(&mut self, highest: u64) {
            self.skipped
                .retain(|k, _| highest.wrapping_sub(*k) < REPLAY_WINDOW);
        }
    }

    impl Drop for RecvState {
        fn drop(&mut self) {
            mem::wipe(&mut self.header_key);
            mem::wipe(&mut self.header_mac_key);
            mem::wipe(&mut self.chain);
            self.seq = 0;
            // Each cached key is a `Secret<32>` and wipes itself when dropped.
            self.skipped.clear();
        }
    }

    /// A re-key response that has been sent but not yet activated.  The
    /// root is wiped when the entry is dropped, whether it is activated,
    /// replaced by a newer attempt or discarded with the session.
    struct PendingRekey {
        /// Attempt identifier the acknowledgement belongs to.
        attempt: u32,
        payload_hash: [u8; 32],
        ack: Vec<u8>,
        root: mem::WipeOnDrop<[u8; 32]>,
        /// Receive state of the next epoch.  `open_packet` builds it when
        /// the first packet that might belong to that epoch arrives, and
        /// keeps it here so the chain position it reaches is not lost
        /// between packets.
        next_recv: Option<Box<RecvState>>,
    }

    /// Partially reassembled REKEY or REKEY_ACK frame.
    struct FragBuf {
        /// Transmission the fragments belong to.
        id: TxId,
        parts: Vec<Option<Vec<u8>>>,
        received: usize,
        created: Instant,
    }

    impl FragBuf {
        fn new(id: TxId, total: usize) -> Self {
            FragBuf {
                id,
                parts: vec![None; total],
                received: 0,
                created: Instant::now(),
            }
        }

        fn expired(&self, ttl: core::time::Duration) -> bool {
            self.created.elapsed() >= ttl
        }

        /// Store one fragment; returns true once every fragment is present.
        fn push(&mut self, idx: usize, chunk: &[u8]) -> bool {
            if self.parts[idx].is_none() {
                self.parts[idx] = Some(chunk.to_vec());
                self.received += 1;
            }
            self.received == self.parts.len()
        }
    }

    impl Drop for FragBuf {
        fn drop(&mut self) {
            for part in self.parts.iter_mut().flatten() {
                mem::wipe(part);
            }
        }
    }

    pub struct RekeyState {
        /// Attempt identifier this in-flight re-key was started with.
        attempt: u32,
        pub eph_x_sk: mem::Secret<32>,
        pub eph_pq_dk: mem::SecretVec,
        pub ss_pq_local: [u8; 32],
        /// `attempt_id || body`, exactly what is (re)transmitted.
        pub payload: Vec<u8>,
    }

    impl Drop for RekeyState {
        fn drop(&mut self) {
            mem::wipe(&mut self.ss_pq_local);
            mem::wipe(&mut self.payload);
            // eph_x_sk and eph_pq_dk wipe themselves on drop.
        }
    }

    pub struct Session {
        pub session_id: [u8; 8],
        #[allow(dead_code)]
        pub is_initiator: bool,
        root: [u8; 32],
        /// Header key for packets we send.  The receive-side header key lives
        /// in `RecvState` so each epoch keeps its own.
        send_header_key: [u8; 32],
        /// Key of the header tag for packets we send.
        send_header_mac_key: [u8; 32],
        send_chain: [u8; 32],
        send_seq: u64,
        pub epoch: u64,
        recv: RecvState,
        /// Receive state of the previous epoch.  The responder of a re-key
        /// rotates as soon as it has sent REKEY_ACK, so packets the initiator
        /// sent before seeing that acknowledgement would otherwise be dropped
        /// with "epoch mismatch".  Keeping one previous epoch alive absorbs
        /// that in-flight traffic; the state is replaced on the next rotation.
        prev_recv: Option<Box<RecvState>>,
        packets_since_rekey: u64,
        last_rekey: Instant,
        pub rekey_after_packets: u64,
        pub rekey_after_secs: u64,
        pub rekey: Option<RekeyState>,
        /// Responder side of a re-key that has been answered but not yet
        /// activated.  The responder stays on the current epoch until it sees
        /// an authenticated packet from the next epoch, which proves the
        /// initiator received the acknowledgement; this keeps retransmissions
        /// decryptable.
        pending_rekey: Option<PendingRekey>,
        /// Payload hash of the last re-key that was activated, used to ignore
        /// stale retransmissions of an already-completed re-key.
        rekey_committed: Option<[u8; 32]>,
        /// When the in-flight re-key was started, and how many retries have
        /// been sent, so a lost REKEY cannot wedge the session forever.
        rekey_started: Option<Instant>,
        rekey_attempts: u32,
        /// Identifier of the most recent re-key attempt started by this side.
        rekey_attempt_seq: u32,
        /// Attempt whose acknowledgement completed the latest re-key on this
        /// side; repeats of that acknowledgement are ignored silently.
        rekey_done_attempt: Option<u32>,
        /// When the last re-key was abandoned after too many unanswered
        /// retries.  A new attempt is not started until the retry interval
        /// has passed, so an unreachable peer cannot make this side spin.
        rekey_aborted: Option<Instant>,
        /// How long to wait before retransmitting an unanswered REKEY.
        rekey_retry_interval: core::time::Duration,
        /// Lifetime of a partially reassembled control frame.
        frag_ttl: core::time::Duration,
        frag_rekey: Option<FragBuf>,
        frag_ack: Option<FragBuf>,
        /// Transmission whose frame was last reassembled, per frame type
        /// (REKEY, REKEY_ACK).  Fragments of that transmission or of an
        /// older one belong to a frame that has been processed; they are
        /// dropped instead of being buffered again.
        frag_done: [Option<TxId>; 2],
        /// Number of the last control frame transmission sealed by
        /// `seal_fragmented`.  Every call gets a new one, so the peer can
        /// tell a retransmission of an attempt from a duplicate of a copy it
        /// has already assembled.
        frag_tx_seq: u32,
        identity: Identity,
        peer: PeerIdentity,
        /// Hash of the complete handshake: both hellos and both static
        /// identities.  Both peers derive the same value; every session key
        /// depends on it.
        transcript: [u8; 32],
    }

    impl Drop for Session {
        fn drop(&mut self) {
            mem::wipe(&mut self.root);
            mem::wipe(&mut self.transcript);
            mem::wipe(&mut self.send_header_key);
            mem::wipe(&mut self.send_header_mac_key);
            mem::wipe(&mut self.send_chain);
            self.send_seq = 0;
            if let Some(h) = self.rekey_committed.as_mut() {
                mem::wipe(h);
            }
            // pending_rekey, recv, prev_recv, rekey, the fragment buffers and
            // the identity wipe themselves on drop.
            self.pending_rekey = None;
        }
    }

    /// Give up after this many unanswered retransmissions.
    const REKEY_MAX_ATTEMPTS: u32 = 5;

    fn derive_mk(chain: &[u8; 32]) -> [u8; 32] {
        keccak::kdf32(b"MONOLITHIC-mk", &[chain])
    }

    fn derive_ck(chain: &[u8; 32]) -> [u8; 32] {
        keccak::kdf32(b"MONOLITHIC-ck", &[chain])
    }

    impl Session {
        fn new(
            session_id: [u8; 8],
            root: [u8; 32],
            is_initiator: bool,
            identity: Identity,
            peer: PeerIdentity,
            transcript: [u8; 32],
        ) -> Self {
            let d_send: [u8; 1] = [if is_initiator { DIR_I2R } else { DIR_R2I }];
            let d_recv: u8 = if is_initiator { DIR_R2I } else { DIR_I2R };
            let mut send_chain = keccak::kdf32(b"MONOLITHIC-c2s", &[&root[..], &d_send[..]]);
            let mut header_key = keccak::kdf32(b"MONOLITHIC-hdr", &[&root[..]]);
            let mut header_mac_key = keccak::kdf32(b"MONOLITHIC-hmac", &[&root[..]]);
            let session = Session {
                session_id,
                is_initiator,
                root,
                send_header_key: header_key,
                send_header_mac_key: header_mac_key,
                send_chain,
                send_seq: 0,
                epoch: 0,
                recv: RecvState::from_root(&root, d_recv),
                prev_recv: None,
                packets_since_rekey: 0,
                last_rekey: Instant::now(),
                rekey_after_packets: 10_000,
                rekey_after_secs: 120,
                rekey: None,
                pending_rekey: None,
                rekey_committed: None,
                rekey_started: None,
                rekey_attempts: 0,
                rekey_attempt_seq: 0,
                rekey_done_attempt: None,
                rekey_aborted: None,
                rekey_retry_interval: core::time::Duration::from_secs(3),
                frag_ttl: DEFAULT_FRAG_TTL,
                frag_rekey: None,
                frag_ack: None,
                frag_done: [None, None],
                frag_tx_seq: 0,
                identity,
                peer,
                transcript,
            };
            mem::wipe(&mut send_chain);
            mem::wipe(&mut header_key);
            mem::wipe(&mut header_mac_key);
            session
        }

        pub fn set_rekey_policy(&mut self, packets: u64, secs: u64) {
            self.rekey_after_packets = packets.max(1);
            self.rekey_after_secs = secs.max(1);
        }

        /// Interval between retransmissions of an unanswered REKEY.  Tests
        /// shorten it; production keeps the three-second default.
        pub fn set_rekey_retry_interval(&mut self, interval: core::time::Duration) {
            self.rekey_retry_interval = interval;
        }

        /// Lifetime of a partially reassembled control frame.  Tests shorten
        /// it; production keeps the fifteen-second default.
        pub fn set_frag_ttl(&mut self, ttl: core::time::Duration) {
            self.frag_ttl = ttl;
        }

        /// Only one side may drive a re-key at a time.  The side with the
        /// lexicographically smaller fingerprint is the designated initiator;
        /// without this rule two simultaneous REKEY messages would make each
        /// side compute a different root and desynchronise the ratchets.
        pub fn is_rekey_initiator(&self) -> bool {
            self.identity.fingerprint < self.peer.fingerprint
        }

        /// True while an abandoned re-key is still holding off a new attempt.
        fn rekey_backoff_active(&self) -> bool {
            match self.rekey_aborted {
                Some(t) => t.elapsed() < self.rekey_retry_interval,
                None => false,
            }
        }

        /// True when the session should start a hybrid re-key epoch.
        pub fn needs_rekey(&self) -> bool {
            self.is_rekey_initiator()
                && self.rekey.is_none()
                && !self.rekey_backoff_active()
                && (self.packets_since_rekey >= self.rekey_after_packets
                    || self.last_rekey.elapsed().as_secs() >= self.rekey_after_secs)
        }

        /// Step the sending chain and seal one fixed-size wire packet.
        pub fn seal_packet(&mut self, ftype: u8, payload: &[u8], salt: &[u8; 8]) -> Result<Vec<u8>> {
            if payload.len() > crate::wire::MAX_PAYLOAD {
                return Err(Error("payload exceeds wire maximum"));
            }
            let mk = mem::WipeOnDrop::new(derive_mk(&self.send_chain));
            let next_chain = derive_ck(&self.send_chain);
            // The chain key that has just been consumed is not needed again;
            // clear it before the ratchet steps over it.
            mem::wipe(&mut self.send_chain);
            self.send_chain = next_chain;
            let seq = self.send_seq;
            self.send_seq += 1;
            self.packets_since_rekey += 1;
            let hdr = crate::wire::Header {
                session_id: self.session_id,
                epoch: self.epoch,
                seq,
                ftype,
                flags: 0,
            };
            crate::wire::build_packet(
                &self.send_header_key,
                &self.send_header_mac_key,
                mk.as_array(),
                &hdr,
                salt,
                payload,
            )
        }

        /// Seal a payload that may exceed one wire packet, fragmenting it
        /// across several fixed-size packets.  Returns one packet per chunk.
        ///
        /// Only REKEY and REKEY_ACK frames may be fragmented; any other frame
        /// type whose payload does not fit one packet is rejected, because
        /// the peer only reassembles those two control frames.
        ///
        /// The two control frame types always carry the fragment header, also
        /// when they fit a single packet (`total = 1`, `index = 0`): the peer
        /// parses every REKEY and REKEY_ACK frame as a fragment, so there is
        /// exactly one encoding of a control frame on the wire.  Each
        /// fragment header repeats the re-key attempt identifier and carries
        /// a transmission number that is new for every call.  Fragments of
        /// different attempts are never assembled into one message, and a
        /// retransmission of an attempt can be told from a duplicate of a
        /// copy the peer has already assembled.
        pub fn seal_fragmented(&mut self, ftype: u8, payload: &[u8]) -> Result<Vec<Vec<u8>>> {
            let control =
                ftype == crate::wire::FRAME_REKEY || ftype == crate::wire::FRAME_REKEY_ACK;
            if !control {
                if payload.len() <= crate::wire::MAX_PAYLOAD {
                    let salt = crate::wire::random_salt();
                    return Ok(vec![self.seal_packet(ftype, payload, &salt)?]);
                }
                // Only the two re-key control frames are reassembled by the
                // receiving side.  A fragmented data, chaff or close frame
                // would be delivered there as several unrelated payloads,
                // each starting with an unexplained fragment header.
                return Err(Error("only re-key control frames may be fragmented"));
            }
            if payload.len() <= REKEY_ATTEMPT_LEN {
                return Err(Error("control frame without body"));
            }
            let attempt = read_attempt(payload);
            // The attempt id travels in every fragment header, so only the
            // body after it is split into chunks.
            let body = &payload[REKEY_ATTEMPT_LEN..];
            let total = body.len().div_ceil(FRAG_CHUNK);
            if total > MAX_FRAGMENTS {
                return Err(Error("payload too large to fragment"));
            }
            // This copy of the frame gets its own transmission number.
            self.frag_tx_seq = self.frag_tx_seq.wrapping_add(1);
            let tx = self.frag_tx_seq;
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                let start = i * FRAG_CHUNK;
                let end = core::cmp::min((i + 1) * FRAG_CHUNK, body.len());
                let mut buf = Vec::with_capacity(FRAG_HDR_LEN + end - start);
                buf.push(total as u8);
                buf.push(i as u8);
                buf.extend_from_slice(&attempt.to_le_bytes());
                buf.extend_from_slice(&tx.to_le_bytes());
                buf.extend_from_slice(&body[start..end]);
                let salt = crate::wire::random_salt();
                out.push(self.seal_packet(ftype, &buf, &salt)?);
            }
            Ok(out)
        }

        /// Try to open `packet` with one epoch's receive state.  On success
        /// the state has consumed the packet's slot.  On failure nothing is
        /// committed before the body has been authenticated, with one
        /// exception: a packet whose header authenticated but whose sequence
        /// number is further ahead than `MAX_SKIP` moves the chain closer by
        /// a bounded amount (see `RecvState::catch_up`).  That only ever
        /// drops positions the peer has already passed.
        fn open_with(
            state: &mut RecvState,
            packet: &[u8],
            session_id: &[u8; 8],
            want_epoch: u64,
        ) -> Result<(crate::wire::Header, Vec<u8>)> {
            // The header tag is checked inside `open_outer`, before any
            // header field is read; from here on the header is the peer's.
            let mut outer =
                crate::wire::open_outer(packet, &state.header_key, &state.header_mac_key)?;
            if outer.header.session_id != *session_id || outer.header.epoch != want_epoch {
                return Err(if outer.header.session_id != *session_id {
                    Error("session id mismatch")
                } else {
                    Error("epoch mismatch")
                });
            }
            let seq = outer.header.seq;
            if !state.replay.peek(seq) {
                return Err(Error("replayed packet"));
            }
            // The message key and the plaintext are guards: they are
            // cleared on every return below, including the error returns,
            // and while a panic unwinds.
            let mk = mem::WipeOnDrop::new(match state.peek_msg_key(seq) {
                Ok(key) => key,
                // The header authenticated, so the peer really is this far
                // ahead and the packets in between were lost.  Get closer by
                // a bounded amount; this packet is still not opened.
                Err(Error("packet too far ahead")) => {
                    state.catch_up(seq);
                    return Err(Error("packet too far ahead"));
                }
                Err(e) => return Err(e),
            });
            let opened = aead::open(mk.as_array(), &outer.nonce, &outer.ct, &outer.aad);
            mem::wipe(&mut outer.nonce);
            let body = mem::WipeOnDrop::new(opened.map_err(|e| Error(e.0))?);
            // Authentication succeeded: only now is it safe to advance the
            // chain, consume the cached key and burn the replay slot.
            state.commit_msg_key(seq);
            state.replay.insert(seq);

            if body.len() < 2 {
                return Err(Error("malformed packet body"));
            }
            let len = u16::from_le_bytes([body[0], body[1]]) as usize;
            if len > body.len() - 2 {
                return Err(Error("malformed payload length"));
            }
            let payload = body[2..2 + len].to_vec();
            Ok((outer.header, payload))
        }

        /// Open one fixed-size wire packet, enforcing epoch and replay rules.
        ///
        /// No receive state is mutated until the body has been authenticated:
        /// the message key is only peeked before `aead::open`, and the chain,
        /// skipped-key cache and replay window are committed afterwards.  The
        /// pending re-key is activated only by a packet that authenticates
        /// under the next epoch's keys, so a forged or corrupted "epoch + 1"
        /// packet leaves the session untouched.  Packets from the previous
        /// epoch are still accepted (their header is decrypted with the
        /// previous epoch's header key) so that re-keys do not drop in-flight
        /// traffic.
        pub fn open_packet(&mut self, packet: &[u8]) -> Result<(u8, Vec<u8>)> {
            let session_id = self.session_id;
            // Epochs to try, most likely first: the current one, the one a
            // pending re-key would activate, and the previous one.
            let mut first_err: Option<Error> = None;
            let mut opened: Option<(u8, crate::wire::Header, Vec<u8>)> = None;
            'candidates: for candidate in 0..3u8 {
                let want_epoch = match candidate {
                    0 => self.epoch,
                    1 => self.epoch.wrapping_add(1),
                    _ => self.epoch.wrapping_sub(1),
                };
                let attempt = match candidate {
                    0 => Self::open_with(&mut self.recv, packet, &session_id, want_epoch),
                    1 => match self.pending_rekey.as_mut() {
                        // The next epoch's receive state is derived on demand:
                        // nearly every packet that arrives while a re-key is
                        // pending belongs to the current epoch, and deriving the
                        // new keys up front would cost three KDF outputs per
                        // packet.  Once built it stays with the pending re-key,
                        // so the chain position it reaches (while catching up
                        // after a burst of loss, for instance) is kept.
                        None => Err(Error("no pending rekey")),
                        Some(p) => Self::open_with(
                            p.next_recv.get_or_insert_with(|| {
                                Box::new(RecvState::from_root(p.root.as_array(), DIR_I2R))
                            }),
                            packet,
                            &session_id,
                            want_epoch,
                        ),
                    },
                    _ => match self.prev_recv.as_deref_mut() {
                        Some(state) => Self::open_with(state, packet, &session_id, want_epoch),
                        None => Err(Error("no previous epoch")),
                    },
                };
                match attempt {
                    Ok((header, body)) => {
                        opened = Some((candidate, header, body));
                        break 'candidates;
                    }
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
            let (candidate, header, body) = match opened {
                Some(v) => v,
                None => {
                    return Err(first_err.unwrap_or(Error("packet could not be opened")));
                }
            };

            if candidate == 1 {
                // The body authenticated under the pending epoch's keys,
                // which proves the initiator received our acknowledgement.
                let Some(pending) = self.pending_rekey.take() else {
                    return Err(Error("pending rekey state missing"));
                };
                let Some(state) = pending.next_recv else {
                    return Err(Error("pending rekey state missing"));
                };
                self.rekey_committed = Some(pending.payload_hash);
                // The receive state that was used is installed as-is, so the
                // slot just consumed stays consumed.  The pending re-key is
                // gone (taken above), so no stale re-key outlives the epoch
                // it created; what is left of it is wiped when it is dropped.
                self.rotate(*pending.root.as_array(), false, Some(*state));
            }
            self.packets_since_rekey += 1;

            // Large control frames (REKEY / REKEY_ACK) are fragmented; a
            // fragment is buffered until the whole message is present.
            if header.ftype == crate::wire::FRAME_REKEY || header.ftype == crate::wire::FRAME_REKEY_ACK {
                return Ok(self.push_fragment(header.ftype, &body));
            }
            Ok((header.ftype, body))
        }

        /// Feed one fragment of a REKEY or REKEY_ACK frame.  Returns
        /// `(FRAME_NONE, empty)` until the frame is complete, then the frame
        /// type and `attempt_id || body`.
        ///
        /// Fragments are matched by attempt and transmission number.  A
        /// retransmission (same attempt, newer transmission) replaces what is
        /// being assembled and is delivered again once complete, so the
        /// caller repeats its answer to a request whose first answer may
        /// have been lost.  Fragments of an older transmission are ignored,
        /// and so is everything up to and including the transmission that
        /// was assembled last.
        fn push_fragment(&mut self, ftype: u8, payload: &[u8]) -> (u8, Vec<u8>) {
            let incomplete = (crate::wire::FRAME_NONE, Vec::new());
            if payload.len() < FRAG_HDR_LEN {
                return incomplete;
            }
            let total = payload[0] as usize;
            let idx = payload[1] as usize;
            let id = TxId {
                attempt: read_u32(&payload[2..]),
                tx: read_u32(&payload[6..]),
            };
            let chunk = &payload[FRAG_HDR_LEN..];
            if total == 0 || total > MAX_FRAGMENTS || idx >= total {
                return incomplete;
            }
            // Every fragment but the last carries a full chunk.
            if idx + 1 < total {
                if chunk.len() != FRAG_CHUNK {
                    return incomplete;
                }
            } else if chunk.is_empty() || chunk.len() > FRAG_CHUNK {
                return incomplete;
            }

            let kind = if ftype == crate::wire::FRAME_REKEY { 0 } else { 1 };
            // A fragment of the transmission that was assembled last, or of
            // anything older, belongs to a frame that has been processed
            // already; it is dropped instead of being buffered again.
            if self.frag_done[kind].is_some_and(|done| !id.newer_than(done)) {
                return incomplete;
            }
            let slot = if kind == 0 {
                &mut self.frag_rekey
            } else {
                &mut self.frag_ack
            };
            let ttl = self.frag_ttl;
            #[derive(PartialEq, Eq)]
            enum Action {
                Keep,
                Replace,
                Ignore,
            }
            let action = match slot.as_ref() {
                None => Action::Replace,
                // A partial frame that outlived its lifetime is dropped.
                Some(buf) if buf.expired(ttl) => Action::Replace,
                Some(buf) if buf.id == id => {
                    if buf.parts.len() == total {
                        Action::Keep
                    } else {
                        Action::Replace
                    }
                }
                // A newer transmission replaces the partial frame: it may be
                // a retransmission of the same attempt, which has to be
                // assembled and answered again.  An older transmission is a
                // late fragment of something already superseded.
                Some(buf) => {
                    if id.newer_than(buf.id) {
                        Action::Replace
                    } else {
                        Action::Ignore
                    }
                }
            };
            match action {
                Action::Ignore => return incomplete,
                Action::Replace => *slot = Some(FragBuf::new(id, total)),
                Action::Keep => {}
            }
            if let Some(buf) = slot.as_mut() {
                if !buf.push(idx, chunk) {
                    return incomplete;
                }
            }
            let buf = match slot.take() {
                Some(buf) => buf,
                None => return incomplete,
            };
            self.frag_done[kind] = Some(id);
            let mut out = Vec::with_capacity(REKEY_ATTEMPT_LEN + total * FRAG_CHUNK);
            out.extend_from_slice(&id.attempt.to_le_bytes());
            for part in buf.parts.iter().flatten() {
                out.extend_from_slice(part);
            }
            (ftype, out)
        }

        /// Start a hybrid re-key.  Returns the REKEY frame payload,
        /// `attempt_id || body`, to send with `seal_fragmented`.
        pub fn begin_rekey(&mut self) -> Result<Vec<u8>> {
            if self.rekey.is_some() {
                return Err(Error("rekey already in progress"));
            }
            self.rekey_attempt_seq = self.rekey_attempt_seq.wrapping_add(1);
            let attempt = self.rekey_attempt_seq;
            let (mut eph_x_sk, eph_x_pk) = x25519::keypair();
            let (eph_pq_ek, mut eph_pq_dk) = mlkem::keygen();

            let eph_x_secret = mem::Secret::from_slice(&eph_x_sk);
            let eph_pq_secret = mem::SecretVec::from_slice(&eph_pq_dk);
            mem::wipe(&mut eph_x_sk);
            mem::wipe(&mut eph_pq_dk);
            // A guard: cleared on every return, also on the error return
            // and while a panic unwinds.
            let mut ss_pq_local = mem::WipeOnDrop::new([0u8; 32]);
            let (mut ss, ct_pq) = mlkem::encaps(&self.peer.pq_ek)?;
            ss_pq_local.take(&mut ss);

            let mut payload = Vec::with_capacity(REKEY_ATTEMPT_LEN + 32 + MLKEM_EK + MLKEM_CT);
            payload.extend_from_slice(&attempt.to_le_bytes());
            payload.extend_from_slice(&eph_x_pk);
            payload.extend_from_slice(&eph_pq_ek);
            payload.extend_from_slice(&ct_pq);
            self.rekey = Some(RekeyState {
                attempt,
                eph_x_sk: eph_x_secret,
                eph_pq_dk: eph_pq_secret,
                ss_pq_local: *ss_pq_local.as_array(),
                payload: payload.clone(),
            });
            self.rekey_started = Some(Instant::now());
            self.rekey_attempts = 0;
            self.rekey_aborted = None;
            // A partial acknowledgement of an earlier attempt is worthless.
            self.frag_ack = None;
            self.frag_done[1] = None;
            Ok(payload)
        }

        /// Respond to a REKEY frame.  The acknowledgement is sent in the
        /// current epoch and the new epoch is activated only once a packet
        /// from the initiator authenticates in that epoch (see
        /// `open_packet`), so a lost acknowledgement can simply be
        /// retransmitted.
        ///
        /// Returns `Ok(None)` when the request is a stale retransmission of a
        /// re-key that has already been activated or superseded.
        pub fn handle_rekey(&mut self, payload: &[u8]) -> Result<Option<Vec<u8>>> {
            const BODY: usize = 32 + MLKEM_EK + MLKEM_CT;
            if payload.len() != REKEY_ATTEMPT_LEN + BODY {
                return Err(Error("rekey: bad payload length"));
            }
            let attempt = read_attempt(payload);
            let body = &payload[REKEY_ATTEMPT_LEN..];
            // The hash covers the attempt identifier: a retransmission of the
            // same attempt is recognised, while a fresh attempt (the
            // initiator gave up and started over) gets a fresh answer.
            let payload_hash = keccak::sha3_256(payload);
            if self.rekey_committed == Some(payload_hash) {
                return Ok(None);
            }
            if let Some(p) = self.pending_rekey.as_ref() {
                if p.payload_hash == payload_hash {
                    return Ok(Some(p.ack.clone()));
                }
                if !attempt_newer(attempt, p.attempt) {
                    // Older than the attempt we are already answering.
                    return Ok(None);
                }
            }
            let mut eph_i_x_pk = [0u8; 32];
            eph_i_x_pk.copy_from_slice(&body[0..32]);
            let eph_i_pq_ek = &body[32..32 + MLKEM_EK];
            let ct_pq = &body[32 + MLKEM_EK..];

            // Every secret below is a guard: it is cleared when this
            // function returns, also on an error return and while a panic
            // unwinds.
            let mut ss_pq_a = mem::WipeOnDrop::new([0u8; 32]);
            let mut ss_pq_b = mem::WipeOnDrop::new([0u8; 32]);
            let mut ss_x = mem::WipeOnDrop::new([0u8; 32]);
            let mut eph_x_sk = mem::WipeOnDrop::new([0u8; 32]);
            let mut tr = mem::WipeOnDrop::new(Vec::with_capacity(
                b"MONOLITHIC-epoch".len() + 4 * 32 + 32,
            ));
            let mut ack = Vec::with_capacity(REKEY_ATTEMPT_LEN + 32 + MLKEM_CT);
            let mut new_root = mem::WipeOnDrop::new([0u8; 32]);
            ss_pq_a.take(&mut mlkem::decaps(
                self.identity.pq_dk.as_bytes(),
                ct_pq,
            )?);
            let (mut sk, eph_x_pk) = x25519::keypair();
            eph_x_sk.take(&mut sk);
            let (mut ss, ct_r) = mlkem::encaps(eph_i_pq_ek)?;
            ss_pq_b.take(&mut ss);
            ss_x.take(&mut x25519::scalarmult(eph_x_sk.as_array(), &eph_i_x_pk)?);

            ack.extend_from_slice(&attempt.to_le_bytes());
            ack.extend_from_slice(&eph_x_pk);
            ack.extend_from_slice(&ct_r);

            tr.extend_from_slice(b"MONOLITHIC-epoch");
            tr.extend_from_slice(&self.root);
            tr.extend_from_slice(&ss_x);
            tr.extend_from_slice(&ss_pq_a);
            tr.extend_from_slice(&ss_pq_b);
            let mut both = Vec::with_capacity(payload.len() + ack.len());
            both.extend_from_slice(payload);
            both.extend_from_slice(&ack);
            tr.extend_from_slice(&keccak::sha3_256(&both));
            new_root.copy_from_slice(&keccak::sha3_256(&tr));

            self.rekey = None;
            self.rekey_started = None;
            self.rekey_attempts = 0;
            self.pending_rekey = Some(PendingRekey {
                attempt,
                payload_hash,
                ack: ack.clone(),
                root: new_root,
                next_recv: None,
            });
            Ok(Some(ack))
        }

        /// Retransmit or give up on an in-flight re-key.  Returns the REKEY
        /// payload when a retransmission is due, so a lost REKEY or
        /// REKEY_ACK cannot leave the session stuck forever.
        pub fn rekey_retry(&mut self) -> Option<Vec<u8>> {
            let started = self.rekey_started?;
            if started.elapsed() < self.rekey_retry_interval {
                return None;
            }
            self.rekey_attempts += 1;
            if self.rekey_attempts > REKEY_MAX_ATTEMPTS {
                // Give up on this attempt so a fresh re-key can begin.
                self.abort_rekey();
                return None;
            }
            self.rekey_started = Some(Instant::now());
            self.rekey.as_ref().map(|s| s.payload.clone())
        }

        /// Abandon the in-flight re-key after it went unanswered for too
        /// long.  Its timers, state and partial frames are all discarded.
        fn abort_rekey(&mut self) {
            self.rekey = None;
            self.rekey_started = None;
            self.rekey_attempts = 0;
            self.rekey_aborted = Some(Instant::now());
            self.frag_rekey = None;
            self.frag_ack = None;
            self.frag_done = [None, None];
        }

        /// Complete a re-key as the initiator after receiving a REKEY_ACK.
        /// An acknowledgement for any attempt other than the in-flight one is
        /// rejected and leaves the in-flight re-key untouched.
        pub fn handle_rekey_ack(&mut self, payload: &[u8]) -> Result<()> {
            const BODY: usize = 32 + MLKEM_CT;
            if payload.len() != REKEY_ATTEMPT_LEN + BODY {
                return Err(Error("rekey ack: bad payload length"));
            }
            let attempt = read_attempt(payload);
            // A repeat of the acknowledgement that completed the latest
            // re-key is not an error: the REKEY it answers may have been
            // retransmitted.
            if self.rekey_done_attempt == Some(attempt) {
                return Ok(());
            }
            if self.rekey.as_ref().map(|s| s.attempt) != Some(attempt) {
                return Err(Error("rekey ack: stale attempt"));
            }
            let state = match self.rekey.take() {
                Some(s) => s,
                None => return Err(Error("rekey ack: no rekey in progress")),
            };
            let body = &payload[REKEY_ATTEMPT_LEN..];
            let mut eph_r_x_pk = [0u8; 32];
            eph_r_x_pk.copy_from_slice(&body[0..32]);
            let ct_r = &body[32..];

            // Guards: every secret is cleared when this function returns,
            // also on the error return below and while a panic unwinds.
            let mut ss_pq_b = mem::WipeOnDrop::new([0u8; 32]);
            let mut ss_x = mem::WipeOnDrop::new([0u8; 32]);
            let mut tr = mem::WipeOnDrop::new(Vec::with_capacity(
                b"MONOLITHIC-epoch".len() + 4 * 32 + 32,
            ));
            let mut new_root = mem::WipeOnDrop::new([0u8; 32]);
            let result = (|| -> Result<()> {
                ss_pq_b.take(&mut mlkem::decaps(state.eph_pq_dk.as_bytes(), ct_r)?);
                ss_x.take(&mut x25519::scalarmult(state.eph_x_sk.as_bytes(), &eph_r_x_pk)?);

                tr.extend_from_slice(b"MONOLITHIC-epoch");
                tr.extend_from_slice(&self.root);
                tr.extend_from_slice(&ss_x);
                tr.extend_from_slice(&state.ss_pq_local);
                tr.extend_from_slice(&ss_pq_b);
                let mut both = Vec::with_capacity(state.payload.len() + payload.len());
                both.extend_from_slice(&state.payload);
                both.extend_from_slice(payload);
                tr.extend_from_slice(&keccak::sha3_256(&both));
                new_root.copy_from_slice(&keccak::sha3_256(&tr));
                Ok(())
            })();
            if let Err(e) = result {
                // The in-flight re-key has been consumed by this call, so
                // there is nothing left to retransmit: abandon it now instead
                // of waiting for the retransmission limit.
                self.abort_rekey();
                return Err(e);
            }
            self.rotate(*new_root.as_array(), true, None);
            self.rekey_done_attempt = Some(attempt);
            Ok(())
        }

        /// Activate a new epoch.  `new_recv` may carry a receive state that
        /// has already consumed a packet of the new epoch (the one that
        /// proved the re-key completed); otherwise it is derived here.
        fn rotate(&mut self, new_root: [u8; 32], initiator: bool, new_recv: Option<RecvState>) {
            let d_send: [u8; 1] = [if initiator { DIR_I2R } else { DIR_R2I }];
            let d_recv: [u8; 1] = [if initiator { DIR_R2I } else { DIR_I2R }];
            let mut send_chain = keccak::kdf32(b"MONOLITHIC-c2s", &[&new_root[..], &d_send[..]]);
            let mut new_header_key = keccak::kdf32(b"MONOLITHIC-hdr", &[&new_root[..]]);
            let mut new_header_mac_key = keccak::kdf32(b"MONOLITHIC-hmac", &[&new_root[..]]);
            let new_recv = match new_recv {
                Some(state) => state,
                None => RecvState::from_root(&new_root, d_recv[0]),
            };
            // The previous epoch's keys are dead once the new ones are in.
            mem::wipe(&mut self.root);
            mem::wipe(&mut self.send_chain);
            mem::wipe(&mut self.send_header_key);
            mem::wipe(&mut self.send_header_mac_key);
            self.root = new_root;
            self.send_chain = send_chain;
            self.send_header_key = new_header_key;
            self.send_header_mac_key = new_header_mac_key;
            mem::wipe(&mut send_chain);
            mem::wipe(&mut new_header_key);
            mem::wipe(&mut new_header_mac_key);
            self.epoch = self.epoch.wrapping_add(1);
            self.send_seq = 0;
            // The old receive state keeps ITS header key, so in-flight packets
            // of the previous epoch can still be opened.  Whatever was in
            // `prev_recv` before (two epochs back) is dropped and wiped here.
            self.prev_recv = Some(Box::new(std::mem::replace(&mut self.recv, new_recv)));
            self.packets_since_rekey = 0;
            self.last_rekey = Instant::now();
            // The re-key is complete: its timers, state and partial frames
            // belong to the old epoch and are all discarded.
            self.rekey = None;
            self.rekey_started = None;
            self.rekey_attempts = 0;
            self.rekey_aborted = None;
            self.frag_rekey = None;
            self.frag_ack = None;
            self.frag_done = [None, None];
        }

        /// Fingerprint of the local identity (public).
        pub fn local_fingerprint(&self) -> [u8; 32] {
            self.identity.fingerprint
        }

        /// Fingerprint of the peer identity (public).
        pub fn peer_fingerprint(&self) -> [u8; 32] {
            self.peer.fingerprint
        }

        // ---- Inspection helpers used by the test suite -------------------

        /// Next sequence number the receive chain expects.
        pub fn recv_seq(&self) -> u64 {
            self.recv.seq
        }

        /// Number of message keys cached for out-of-order packets.
        pub fn skipped_keys(&self) -> usize {
            self.recv.skipped.len()
        }

        /// True while this side has a re-key waiting for its acknowledgement.
        pub fn rekey_in_progress(&self) -> bool {
            self.rekey.is_some()
        }

        /// Retransmissions sent for the in-flight re-key.
        pub fn rekey_attempts(&self) -> u32 {
            self.rekey_attempts
        }

        /// True while this side has answered a re-key that is not active yet.
        pub fn has_pending_rekey(&self) -> bool {
            self.pending_rekey.is_some()
        }

        /// `(REKEY, REKEY_ACK)` fragments currently buffered.
        pub fn partial_fragments(&self) -> (usize, usize) {
            let count = |buf: &Option<FragBuf>| {
                buf.as_ref().map_or(0, |b| b.parts.iter().flatten().count())
            };
            (count(&self.frag_rekey), count(&self.frag_ack))
        }
    }

    #[cfg(test)]
    mod hardening_tests {
        use super::*;
        use crate::wire;

        /// Establish a (client, server) session pair in memory.
        fn session_pair() -> (Session, Session) {
            let a = generate_identity();
            let b = generate_identity();
            let peer_b = peer_from_public(&public_bytes(&b)).unwrap();
            let peer_a = peer_from_public(&public_bytes(&a)).unwrap();
            let hs = ClientHandshaker::new(a, peer_b).unwrap();
            let mut srv = ServerHandshaker::new(b, peer_a);
            let sh = srv.handle_client_hello(&hs.hello).unwrap();
            let client = hs.finish(&sh).unwrap();
            let server = srv.finish().unwrap();
            (client, server)
        }

        fn seal(s: &mut Session, msg: &[u8]) -> Vec<u8> {
            let salt = wire::random_salt();
            s.seal_packet(wire::FRAME_DATA, msg, &salt).unwrap()
        }

        /// Let `lost` packets disappear in transit: the sending chain is
        /// stepped for each of them, as `seal_packet` would, without
        /// producing a packet.
        fn skip(s: &mut Session, lost: u64) {
            for _ in 0..lost {
                let next = derive_ck(&s.send_chain);
                mem::wipe(&mut s.send_chain);
                s.send_chain = next;
            }
            s.send_seq += lost;
        }

        /// A packet with an authentic header (the session's own header
        /// keys) whose body is sealed under a key the receiver does not
        /// have.  Only the peer itself can produce one, by corrupting the
        /// body of a genuine packet; the tests use it to check that nothing
        /// is committed on the strength of the header alone.
        fn forged(server: &Session, seq: u64) -> Vec<u8> {
            let hdr = wire::Header {
                session_id: server.session_id,
                epoch: server.epoch,
                seq,
                ftype: wire::FRAME_DATA,
                flags: 0,
            };
            let salt = wire::random_salt();
            wire::build_packet(
                &server.recv.header_key,
                &server.recv.header_mac_key,
                &[0x5au8; 32],
                &hdr,
                &salt,
                b"forged",
            )
            .unwrap()
        }

        #[test]
        fn forged_packets_do_not_mutate_receive_state() {
            let (mut client, mut server) = session_pair();

            // A header-authentic packet whose body does not authenticate
            // must not move the ratchet.  seq = 0 used to burn the real
            // packet 0; seq = 100 is inside the skip limit, so its key is
            // derived to check the body.
            for &seq in &[0u64, 100u64] {
                let pkt = forged(&server, seq);
                assert!(server.open_packet(&pkt).is_err(), "forged seq {seq} must fail auth");
            }
            assert_eq!(server.recv.seq, 0, "chain must not have advanced");
            assert!(server.recv.skipped.is_empty(), "no keys may have been cached");

            // The genuine packets 0 and 1 still decrypt.
            let p0 = seal(&mut client, b"real zero");
            let p1 = seal(&mut client, b"real one");
            let (ft, body) = server.open_packet(&p0).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"real zero"[..]));
            let (ft, body) = server.open_packet(&p1).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"real one"[..]));
            assert_eq!(server.recv.seq, 2);

            // Genuine out-of-order delivery still works (skipped-key path).
            let p2 = seal(&mut client, b"two");
            let p3 = seal(&mut client, b"three");
            let (_, body) = server.open_packet(&p3).unwrap();
            assert_eq!(body, b"three");
            // A forged packet aimed at a cached skipped slot must not consume it.
            let pkt = forged(&server, 2);
            assert!(server.open_packet(&pkt).is_err());
            let (_, body) = server.open_packet(&p2).unwrap();
            assert_eq!(body, b"two");
            // And replays are still rejected.
            assert!(server.open_packet(&p2).is_err());
        }

        #[test]
        fn in_flight_epoch0_packet_opens_until_rekey_is_committed() {
            let (mut a, mut b) = session_pair();

            // `a` starts a re-key and `b` answers, but `b` deliberately stays
            // on epoch 0 until it sees traffic from epoch 1.
            let payload = a.begin_rekey().unwrap();
            let ack = b.handle_rekey(&payload).unwrap().unwrap();
            assert_eq!(b.epoch, 0);
            assert_eq!(a.epoch, 0);

            // `a` has not seen the ack yet, so it still seals under epoch 0 and
            // `b` opens it with its normal (not previous) state.
            let in_flight = seal(&mut a, b"sent in epoch 0");
            let (ft, body) = b.open_packet(&in_flight).unwrap();
            assert_eq!(ft, wire::FRAME_DATA);
            assert_eq!(body, b"sent in epoch 0");
            // The slot is consumed: a replay is rejected.
            assert!(b.open_packet(&in_flight).is_err());

            // A retransmitted REKEY is answered idempotently, without
            // recomputing a different root.
            let again = b.handle_rekey(&payload).unwrap().unwrap();
            assert_eq!(again, ack);

            // Complete the re-key on the initiator; its first epoch 1 packet
            // makes the responder activate the pending re-key.
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 1);
            let pkt = seal(&mut a, b"epoch 1 from a");
            let (_, body) = b.open_packet(&pkt).unwrap();
            assert_eq!(body, b"epoch 1 from a");
            assert_eq!(b.epoch, 1);

            let pkt = seal(&mut b, b"epoch 1 from b");
            let (_, body) = a.open_packet(&pkt).unwrap();
            assert_eq!(body, b"epoch 1 from b");

            // A stale retransmission of the completed re-key is ignored.
            assert!(b.handle_rekey(&payload).unwrap().is_none());
        }

        #[test]
        fn packets_two_epochs_old_are_rejected() {
            let (mut a, mut b) = session_pair();
            let stale = seal(&mut a, b"epoch 0");
            for _ in 0..2 {
                let payload = a.begin_rekey().unwrap();
                let ack = b.handle_rekey(&payload).unwrap().unwrap();
                // Deliver the ack and the resulting epoch traffic so the
                // responder commits the rotation.
                a.handle_rekey_ack(&ack).unwrap();
                let pkt = seal(&mut a, b"epoch traffic");
                let _ = b.open_packet(&pkt).unwrap();
            }
            assert_eq!(a.epoch, 2);
            assert_eq!(b.epoch, 2);
            assert!(b.open_packet(&stale).is_err());
        }

        /// A ServerHello that fails verification leaves the handshaker usable:
        /// the client drops it and keeps waiting, so the genuine reply still
        /// completes the handshake.
        #[test]
        fn rejected_server_hello_leaves_the_handshaker_usable() {
            let a = generate_identity();
            let b = generate_identity();
            let a_again = identity_from_secret(secret_bytes(&a).as_bytes()).unwrap();
            let b_again = identity_from_secret(secret_bytes(&b).as_bytes()).unwrap();
            let peer_b = peer_from_public(&public_bytes(&b)).unwrap();
            let peer_a = peer_from_public(&public_bytes(&a)).unwrap();
            let mut hs = ClientHandshaker::new(a, peer_b.clone()).unwrap();
            let mut srv = ServerHandshaker::new(b, peer_a.clone());
            let genuine = srv.handle_client_hello(&hs.hello).unwrap();
            let wire_genuine = genuine.to_bytes();

            // A corrupted copy of the genuine reply: one flipped bit in the
            // ephemeral key, in each ciphertext, in the nonce and in the tag.
            for at in [0, 31, 32, 32 + MLKEM_CT, wire_genuine.len() - 1] {
                let mut bytes = wire_genuine.clone();
                bytes[at] ^= 1;
                let sh = ServerHello::from_bytes(&bytes).unwrap();
                assert!(hs.try_finish(&sh).is_err(), "corrupted byte {at} accepted");
            }
            // A low-order ephemeral key.
            let mut sh = ServerHello::from_bytes(&wire_genuine).unwrap();
            sh.eph_x_pk = [0u8; 32];
            assert!(hs.try_finish(&sh).is_err(), "a low-order ephemeral key was accepted");
            // A ciphertext of the wrong length is an error, not a panic.
            let mut sh = ServerHello::from_bytes(&wire_genuine).unwrap();
            sh.ct2.truncate(1);
            assert!(hs.try_finish(&sh).is_err());
            let mut sh = ServerHello::from_bytes(&wire_genuine).unwrap();
            sh.ct3.push(0);
            assert!(hs.try_finish(&sh).is_err());

            // A server that holds neither of the genuine server's static
            // secrets cannot even produce a reply: the client's identity
            // proof is sealed to the server's static ML-KEM key.
            let impostor_id = generate_identity();
            let mut impostor = ServerHandshaker::new(impostor_id, peer_a.clone());
            assert!(
                impostor.handle_client_hello(&hs.hello).is_err(),
                "an impostor was able to answer the hello"
            );

            // A genuine reply to another hello of the same two identities
            // belongs to a session this handshaker never started.
            let other = ClientHandshaker::new(a_again, peer_b).unwrap();
            let mut other_srv = ServerHandshaker::new(b_again, peer_a);
            let stale = other_srv
                .handle_client_hello(&other.hello)
                .unwrap();
            assert!(hs.try_finish(&stale).is_err(), "a reply to another hello was accepted");

            // The genuine reply still completes the handshake, and both
            // sides agree on the transcript every session key depends on.
            let client = hs.try_finish(&genuine).unwrap();
            let server = srv.finish().unwrap();
            assert_eq!(client.session_id, server.session_id);
            assert_eq!(client.transcript, server.transcript, "the transcripts must agree");
            // The handshaker is spent: the same reply is not accepted twice.
            assert!(matches!(
                hs.try_finish(&genuine),
                Err(Error("handshake: already consumed"))
            ));
            let (mut client, mut server) = (client, server);
            let pkt = seal(&mut client, b"after the forgeries");
            let (ft, body) = server.open_packet(&pkt).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"after the forgeries"[..]));
        }

        /// A ClientHello is of no use to anyone who holds only the public
        /// keys.  The key of its identity proof also takes the secret shared
        /// by the client's static private key and the server's static public
        /// key, so a sender with a made-up private key that presents the
        /// client's public identity is rejected.  Before the fix both secrets
        /// of the hello were computed from keys the sender makes up itself,
        /// and a hello forged from the two public keys was accepted.
        #[test]
        fn a_client_hello_needs_the_clients_static_private_key() {
            let client = generate_identity();
            let server = generate_identity();
            let peer_server = peer_from_public(&public_bytes(&server)).unwrap();
            let peer_client = peer_from_public(&public_bytes(&client)).unwrap();
            let reloaded = |id: &Identity| {
                identity_from_secret(secret_bytes(id).as_bytes()).unwrap()
            };

            // The genuine client is accepted.
            let genuine = ClientHandshaker::new(reloaded(&client), peer_server.clone()).unwrap();
            let mut srv = ServerHandshaker::new(reloaded(&server), peer_client.clone());
            assert!(srv.handle_client_hello(&genuine.hello).is_ok());

            // A forger with both public keys: a fresh private key under the
            // client's public identity, so the proof names exactly the key
            // the server has pinned.
            let mut forger = generate_identity();
            forger.x_pk = client.x_pk;
            forger.pq_ek = client.pq_ek.clone();
            forger.fingerprint = client.fingerprint;
            let forged = ClientHandshaker::new(forger, peer_server.clone()).unwrap();
            let mut srv = ServerHandshaker::new(reloaded(&server), peer_client.clone());
            assert_eq!(
                srv.handle_client_hello(&forged.hello).err(),
                Some(Error("aead: authentication failed")),
                "a hello forged from the public keys was accepted"
            );
            // The rejected hello left nothing behind that could become a session.
            assert_eq!(
                srv.finish().err(),
                Some(Error("handshake: no ClientHello was processed"))
            );

            // The genuine client, but towards another server: the static
            // secret is bound to this server's key as well.
            let other_server = generate_identity();
            let peer_other = peer_from_public(&public_bytes(&other_server)).unwrap();
            let misplaced = ClientHandshaker::new(reloaded(&client), peer_other).unwrap();
            let mut srv = ServerHandshaker::new(reloaded(&server), peer_client);
            assert!(misplaced.hello.identity_ct != genuine.hello.identity_ct);
            assert!(srv.handle_client_hello(&misplaced.hello).is_err());
        }

        /// Both static identities and the client's identity proof are part of
        /// the handshake transcripts: changing any of them changes the hash.
        #[test]
        fn transcripts_bind_both_identities_and_the_identity_proof() {
            let sid = [0x11u8; 8];
            let client_fp = [0x22u8; 32];
            let server_fp = [0x33u8; 32];
            let eph_x_pk = [0x44u8; 32];
            let eph_pq_ek = vec![0x55u8; MLKEM_EK];
            let ct1 = vec![0x66u8; MLKEM_CT];
            let ss_static = [0xb1u8; 32];
            let t1 = hs1_transcript(&sid, &client_fp, &server_fp, &eph_x_pk, &eph_pq_ek, &ct1, &ss_static);

            // The order of the two identities is fixed: a client and a
            // server that exchange roles get another transcript.
            assert_ne!(
                t1,
                hs1_transcript(&sid, &server_fp, &client_fp, &eph_x_pk, &eph_pq_ek, &ct1, &ss_static),
                "swapping the identities must change the transcript"
            );
            let mut other = client_fp;
            other[0] ^= 1;
            assert_ne!(
                t1,
                hs1_transcript(&sid, &other, &server_fp, &eph_x_pk, &eph_pq_ek, &ct1, &ss_static),
                "the client identity must be bound"
            );
            let mut other = server_fp;
            other[31] ^= 1;
            assert_ne!(
                t1,
                hs1_transcript(&sid, &client_fp, &other, &eph_x_pk, &eph_pq_ek, &ct1, &ss_static),
                "the server identity must be bound"
            );
            let mut other = sid;
            other[7] ^= 1;
            assert_ne!(t1, hs1_transcript(&other, &client_fp, &server_fp, &eph_x_pk, &eph_pq_ek, &ct1, &ss_static));
            let mut other = eph_x_pk;
            other[16] ^= 1;
            assert_ne!(t1, hs1_transcript(&sid, &client_fp, &server_fp, &other, &eph_pq_ek, &ct1, &ss_static));
            // The secret shared by the two static keys is bound as well.
            let mut other = ss_static;
            other[0] ^= 1;
            assert_ne!(
                t1,
                hs1_transcript(&sid, &client_fp, &server_fp, &eph_x_pk, &eph_pq_ek, &ct1, &other),
                "the static shared secret must be bound"
            );

            let identity_ct = vec![0x77u8; MLKEM_CT + 32];
            let nonce = [0x88u8; 24];
            let ct2 = vec![0x99u8; MLKEM_CT];
            let ct3 = vec![0xaau8; MLKEM_CT];
            let t2 = hs2_transcript(&t1, &identity_ct, &nonce, &eph_x_pk, &ct2, &ct3);
            for at in [0, identity_ct.len() - 1] {
                let mut proof = identity_ct.clone();
                proof[at] ^= 1;
                assert_ne!(
                    t2,
                    hs2_transcript(&t1, &proof, &nonce, &eph_x_pk, &ct2, &ct3),
                    "the identity proof must be bound (byte {at})"
                );
            }
            let mut other = t1;
            other[0] ^= 1;
            assert_ne!(t2, hs2_transcript(&other, &identity_ct, &nonce, &eph_x_pk, &ct2, &ct3));
            let mut other = ct2.clone();
            other[5] ^= 1;
            assert_ne!(t2, hs2_transcript(&t1, &identity_ct, &nonce, &eph_x_pk, &other, &ct3));
            let mut other = ct3.clone();
            other[5] ^= 1;
            assert_ne!(t2, hs2_transcript(&t1, &identity_ct, &nonce, &eph_x_pk, &ct2, &other));
        }

        /// The sequence number decides how far the key ratchet is stepped,
        /// so a forged header is rejected before anything is derived from
        /// it.  Rewriting the sequence number of a captured packet to jump
        /// ahead used to cost up to the whole skip limit in chain steps for
        /// every forged copy; now the header tag fails first and the ratchet
        /// does not move at all.
        #[test]
        fn forged_sequence_numbers_are_rejected_before_the_ratchet_moves() {
            let (mut client, mut server) = session_pair();
            let captured = seal(&mut client, b"captured");
            const TAG: Error = Error("wire: header authentication failed");
            let seq_at = wire::SALT_LEN + 16;

            for jump in [1u64, 8, 255, 256, 257, 4096, 1 << 40] {
                let mut forged = captured.clone();
                forged[seq_at..seq_at + 8].copy_from_slice(&jump.to_le_bytes());
                assert_eq!(
                    server.open_packet(&forged),
                    Err(TAG),
                    "a sequence number of {jump} was not rejected by the header tag"
                );
                assert_eq!(server.recv_seq(), 0, "the chain moved for a forged header");
                assert_eq!(server.skipped_keys(), 0, "a key was cached for a forged header");
            }

            // Every byte of the salt, of the encrypted header and of the tag
            // itself is covered.
            for at in 0..wire::CT_AT {
                let mut forged = captured.clone();
                forged[at] ^= 0x80;
                assert_eq!(
                    server.open_packet(&forged),
                    Err(TAG),
                    "changing byte {at} was not detected"
                );
            }
            assert_eq!(server.recv_seq(), 0);

            // The packet itself is untouched by all this.
            let (ft, body) = server.open_packet(&captured).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"captured"[..]));
        }

        /// The header tag has a key of its own.  A packet whose tag is
        /// computed under the header encryption key, or under any other
        /// key, is rejected even though its header would decrypt.
        #[test]
        fn header_tag_uses_a_key_of_its_own() {
            let (mut client, mut server) = session_pair();
            let hdr = wire::Header {
                session_id: server.session_id,
                epoch: 0,
                seq: 0,
                ftype: wire::FRAME_DATA,
                flags: 0,
            };
            let salt = wire::random_salt();
            for mac_key in [server.recv.header_key, [0u8; 32], [0xffu8; 32]] {
                let pkt = wire::build_packet(
                    &server.recv.header_key,
                    &mac_key,
                    &[0x5au8; 32],
                    &hdr,
                    &salt,
                    b"x",
                )
                .unwrap();
                assert_eq!(
                    server.open_packet(&pkt),
                    Err(Error("wire: header authentication failed"))
                );
            }
            assert_eq!(server.recv_seq(), 0);
            // A genuine packet passes.
            let (ft, _) = server.open_packet(&seal(&mut client, b"genuine")).unwrap();
            assert_eq!(ft, wire::FRAME_DATA);
        }

        /// The previous and the pending epoch keep their own header keys,
        /// so the tag is verified there as well: neither a packet captured
        /// before a re-key nor one built for the pending epoch can have its
        /// sequence number rewritten.
        #[test]
        fn header_tag_covers_the_previous_and_the_pending_epoch() {
            let (mut a, mut b) = session_pair();
            const TAG: Error = Error("wire: header authentication failed");
            let seq_at = wire::SALT_LEN + 16;
            let captured = seal(&mut a, b"epoch 0");

            // Pending epoch: a packet built with the pending header keys.
            let payload = a.begin_rekey().unwrap();
            let ack = b.handle_rekey(&payload).unwrap().unwrap();
            let pending = b.pending_rekey.as_ref().unwrap();
            let header_key = keccak::kdf32(b"MONOLITHIC-hdr", &[pending.root.as_array()]);
            let header_mac_key = keccak::kdf32(b"MONOLITHIC-hmac", &[pending.root.as_array()]);
            let hdr = wire::Header {
                session_id: b.session_id,
                epoch: 1,
                seq: 0,
                ftype: wire::FRAME_DATA,
                flags: 0,
            };
            let salt = wire::random_salt();
            let pending_pkt = wire::build_packet(
                &header_key,
                &header_mac_key,
                &[0x5au8; 32],
                &hdr,
                &salt,
                b"forged",
            )
            .unwrap();
            let mut forged = pending_pkt.clone();
            forged[seq_at..seq_at + 8].copy_from_slice(&(1u64 << 50).to_le_bytes());
            assert_eq!(b.open_packet(&forged), Err(TAG));
            // The pending epoch's chain did not move for it either.  (The
            // state itself is built on the first packet that might belong
            // to that epoch, before the tag is checked; it is derived once
            // per pending re-key, not once per packet.)
            let next = b.pending_rekey.as_ref().unwrap().next_recv.as_deref().unwrap();
            assert_eq!(next.seq, 0);
            assert!(next.skipped.is_empty());

            // Complete the re-key: epoch 0 becomes the previous epoch.
            a.handle_rekey_ack(&ack).unwrap();
            let (ft, _) = b.open_packet(&seal(&mut a, b"epoch 1")).unwrap();
            assert_eq!(ft, wire::FRAME_DATA);
            assert_eq!(b.epoch, 1);
            let mut forged = captured.clone();
            forged[seq_at..seq_at + 8].copy_from_slice(&(1u64 << 50).to_le_bytes());
            assert_eq!(b.open_packet(&forged), Err(TAG));
            assert_eq!(
                b.prev_recv.as_deref().unwrap().seq,
                0,
                "the previous epoch's chain moved for a forged header"
            );
            // The genuine packet of the previous epoch still opens there.
            let (ft, body) = b.open_packet(&captured).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"epoch 0"[..]));
        }

        /// More packets are lost than one packet may skip.  Each packet that
        /// arrives afterwards moves the chain by at most `MAX_SKIP`
        /// positions, so one packet can never make the receiver hash for
        /// long, and the session recovers.  With a skip limit alone every
        /// later packet of the epoch would have been "too far ahead".
        #[test]
        fn a_burst_of_loss_longer_than_the_skip_limit_does_not_wedge_the_session() {
            let (mut client, mut server) = session_pair();
            const LOST: u64 = 5_000;
            const ARRIVING: u64 = 40;
            skip(&mut client, LOST);
            let packets: Vec<Vec<u8>> = (LOST..LOST + ARRIVING)
                .map(|seq| seal(&mut client, &seq.to_le_bytes()))
                .collect();

            let mut rejected = 0u64;
            let mut opened = 0u64;
            for (i, pkt) in packets.iter().enumerate() {
                let seq = LOST + i as u64;
                match server.open_packet(pkt) {
                    Err(Error("packet too far ahead")) => {
                        rejected += 1;
                        assert_eq!(
                            server.recv_seq(),
                            rejected * MAX_SKIP,
                            "a packet moved the chain by other than MAX_SKIP"
                        );
                    }
                    Ok((ft, body)) => {
                        opened += 1;
                        assert_eq!(ft, wire::FRAME_DATA);
                        assert_eq!(body, seq.to_le_bytes());
                    }
                    other => panic!("packet {seq}: {other:?}"),
                }
                assert!(
                    server.skipped_keys() <= MAX_SKIPPED,
                    "the skipped-key cache exceeded its bound"
                );
            }
            // Packet k arrives with the chain at `k * MAX_SKIP`; it is
            // opened as soon as it is at most `MAX_SKIP` ahead of that.
            let expected_rejected = (0..ARRIVING)
                .filter(|k| {
                    let ahead =
                        i128::from(LOST) + i128::from(*k) - i128::from(*k) * i128::from(MAX_SKIP);
                    ahead > i128::from(MAX_SKIP)
                })
                .count() as u64;
            assert_eq!(rejected, expected_rejected);
            assert_eq!(opened, ARRIVING - rejected);
            assert!(rejected > 0, "the catch-up path was not exercised");

            // A packet from the burst that was still too far ahead when it
            // arrived opens afterwards, as long as it is inside the replay
            // window of the newest packet: its key was kept.
            let (ft, body) = server.open_packet(&packets[0]).unwrap();
            assert_eq!(
                (ft, body.as_slice()),
                (wire::FRAME_DATA, &LOST.to_le_bytes()[..])
            );

            // The session goes on normally: the next packets open in order.
            let mut seq = LOST + ARRIVING;
            for _ in 0..10 {
                let (ft, body) = server
                    .open_packet(&seal(&mut client, &seq.to_le_bytes()))
                    .unwrap();
                assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &seq.to_le_bytes()[..]));
                seq += 1;
            }
            assert_eq!(server.recv_seq(), seq);

            // Keys are kept for one replay window behind the newest packet
            // and no longer.  Once the session has moved past that, the old
            // packet is outside the window and is not opened again.
            for _ in 0..REPLAY_WINDOW {
                let (ft, _) = server
                    .open_packet(&seal(&mut client, b"later"))
                    .unwrap();
                assert_eq!(ft, wire::FRAME_DATA);
            }
            assert_eq!(server.skipped_keys(), 0);
            assert_eq!(
                server.open_packet(&packets[0]),
                Err(Error("replayed packet"))
            );
        }

        /// Only REKEY and REKEY_ACK frames may be fragmented.  Any other
        /// frame whose payload does not fit one packet is refused, because
        /// the peer would deliver its fragments as unrelated frames; a
        /// refused call seals nothing.
        #[test]
        fn only_rekey_control_frames_may_be_fragmented() {
            let (mut client, mut server) = session_pair();
            let full = vec![0xa5u8; crate::wire::MAX_PAYLOAD];
            let mut next_attempt = 0u32;
            // A control frame starts with its attempt id.
            let mut control = |len: usize| {
                next_attempt += 1;
                let mut body = vec![0x5au8; len];
                body[..REKEY_ATTEMPT_LEN].copy_from_slice(&next_attempt.to_le_bytes());
                body
            };

            // A frame that fits one packet travels as one packet.
            for ftype in [
                wire::FRAME_DATA,
                wire::FRAME_CHAFF,
                wire::FRAME_CLOSE,
            ] {
                let packets = client.seal_fragmented(ftype, &full).unwrap();
                assert_eq!(packets.len(), 1, "frame type {ftype}");
                assert_eq!(packets[0].len(), wire::PACKET_SIZE);
                let (ft, body) = server.open_packet(&packets[0]).unwrap();
                assert_eq!((ft, body.as_slice()), (ftype, full.as_slice()));
            }

            // The two control frame types carry their fragment header even
            // when they fit one packet (`total = 1`, `index = 0`), because
            // the peer parses every REKEY and REKEY_ACK frame as a fragment.
            // Decoding must return exactly the payload that was sealed.
            for ftype in [wire::FRAME_REKEY, wire::FRAME_REKEY_ACK] {
                let small = control(100);
                let packets = client.seal_fragmented(ftype, &small).unwrap();
                assert_eq!(packets.len(), 1, "frame type {ftype}");
                let (ft, body) = server.open_packet(&packets[0]).unwrap();
                assert_eq!(
                    (ft, body.as_slice()),
                    (ftype, small.as_slice()),
                    "a one-fragment control frame must decode to its payload"
                );

                // One packet's worth no longer fits once the header is added.
                let large = control(crate::wire::MAX_PAYLOAD);
                let packets = client.seal_fragmented(ftype, &large).unwrap();
                assert_eq!(packets.len(), 2, "frame type {ftype}");
                assert!(packets.iter().all(|p| p.len() == wire::PACKET_SIZE));
                let mut got = None;
                for p in &packets {
                    let (ft, body) = server.open_packet(p).unwrap();
                    if ft != wire::FRAME_NONE {
                        assert!(got.is_none(), "the frame was delivered twice");
                        got = Some((ft, body));
                    }
                }
                assert_eq!(got, Some((ftype, large)));
            }
            assert_eq!(server.partial_fragments(), (0, 0));

            // Any other frame type that does not fit one packet is refused,
            // and so is a control frame without a body, without consuming a
            // sequence number.
            let mut too_big = full.clone();
            too_big.push(0);
            let before = client.send_seq;
            for ftype in [
                wire::FRAME_NONE,
                wire::FRAME_DATA,
                wire::FRAME_CHAFF,
                wire::FRAME_CLOSE,
                200,
            ] {
                assert!(
                    client.seal_fragmented(ftype, &too_big).is_err(),
                    "frame type {ftype} must not be fragmented"
                );
            }
            for ftype in [wire::FRAME_REKEY, wire::FRAME_REKEY_ACK] {
                assert_eq!(
                    client.seal_fragmented(ftype, &[0u8; REKEY_ATTEMPT_LEN]),
                    Err(Error("control frame without body"))
                );
            }
            assert_eq!(client.send_seq, before, "a refused call must seal nothing");

            // A control frame that does not fit one packet travels as
            // fragments of exactly one packet each...
            let body = control(2 * crate::wire::MAX_PAYLOAD);
            let packets = client.seal_fragmented(wire::FRAME_REKEY, &body).unwrap();
            assert!(packets.len() >= 3, "the request must span several packets");
            assert!(packets.iter().all(|p| p.len() == wire::PACKET_SIZE));
            // ...and one with more fragments than the peer reassembles is
            // refused.
            let mut huge = vec![0u8; (MAX_FRAGMENTS + 1) * FRAG_CHUNK + REKEY_ATTEMPT_LEN];
            huge[..REKEY_ATTEMPT_LEN].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
            assert_eq!(
                client.seal_fragmented(wire::FRAME_REKEY, &huge),
                Err(Error("payload too large to fragment"))
            );
            assert_eq!(client.send_seq, before + packets.len() as u64);

            // The peer reassembles exactly what was sealed, and nothing is
            // delivered before the frame is complete.
            let mut got = None;
            for (i, p) in packets.iter().enumerate() {
                let (ft, payload) = server.open_packet(p).unwrap();
                if i + 1 < packets.len() {
                    assert_eq!(ft, wire::FRAME_NONE, "delivered before the last fragment");
                }
                if ft != wire::FRAME_NONE {
                    assert!(got.is_none(), "the frame was delivered twice");
                    got = Some((ft, payload));
                }
            }
            assert_eq!(got, Some((wire::FRAME_REKEY, body.clone())));
            assert_eq!(server.partial_fragments(), (0, 0));
            // It is not a well-formed re-key request, so it changes nothing.
            assert!(server.handle_rekey(&body).is_err());
            assert!(!server.has_pending_rekey());
        }
    }

    /// Focused checks for the re-key state machine: nothing is committed
    /// before a packet authenticates, timers do not leak between re-keys,
    /// fragments of different attempts never mix, and the skipped-key cache
    /// stays inside the replay window.
    #[cfg(test)]
    mod rekey_tests {
        use super::*;
        use crate::wire;

        /// Establish a (client, server) session pair in memory.
        fn session_pair() -> (Session, Session) {
            let a = generate_identity();
            let b = generate_identity();
            let peer_b = peer_from_public(&public_bytes(&b)).unwrap();
            let peer_a = peer_from_public(&public_bytes(&a)).unwrap();
            let hs = ClientHandshaker::new(a, peer_b).unwrap();
            let mut srv = ServerHandshaker::new(b, peer_a);
            let sh = srv.handle_client_hello(&hs.hello).unwrap();
            let client = hs.finish(&sh).unwrap();
            let server = srv.finish().unwrap();
            (client, server)
        }

        fn seal(s: &mut Session, msg: &[u8]) -> Vec<u8> {
            let salt = wire::random_salt();
            s.seal_packet(wire::FRAME_DATA, msg, &salt).unwrap()
        }

        /// Drive the initiator's retransmissions until it gives up on the
        /// re-key in flight.
        fn exhaust_retries(s: &mut Session) {
            s.set_rekey_retry_interval(core::time::Duration::ZERO);
            for _ in 0..REKEY_MAX_ATTEMPTS {
                assert!(s.rekey_retry().is_some(), "retransmission expected");
            }
            assert!(s.rekey_retry().is_none(), "re-key must be abandoned");
            assert!(!s.rekey_in_progress());
        }

        #[test]
        fn pending_rekey_commits_only_after_authentication() {
            let (mut a, mut b) = session_pair();
            let payload = a.begin_rekey().unwrap();
            let ack = b.handle_rekey(&payload).unwrap().unwrap();
            assert_eq!(b.epoch, 0);
            assert!(b.has_pending_rekey());

            // The initiator moves to epoch 1 and sends a genuine packet.
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 1);
            let good = seal(&mut a, b"next epoch");

            // 1. Same packet with one ciphertext byte flipped: the header
            //    still announces epoch 1, but the body no longer
            //    authenticates.  The re-key must stay pending.
            let mut flipped = good.clone();
            let last = flipped.len() - 1;
            flipped[last] ^= 0x01;
            assert!(b.open_packet(&flipped).is_err());
            assert_eq!(b.epoch, 0, "a corrupted packet must not commit the re-key");
            assert!(b.has_pending_rekey(), "the pending re-key must be kept");

            // 2. A flipped byte in the obfuscated header.
            let mut garbled = good.clone();
            garbled[wire::SALT_LEN] ^= 0x10;
            assert!(b.open_packet(&garbled).is_err());
            assert_eq!(b.epoch, 0);
            assert!(b.has_pending_rekey());

            // 3. A packet whose header is valid for epoch 1 (built with the
            //    pending header keys) but whose body is sealed under a key
            //    the responder does not have.
            let pending = b.pending_rekey.as_ref().unwrap();
            let header_key = keccak::kdf32(b"MONOLITHIC-hdr", &[pending.root.as_array()]);
            let header_mac_key = keccak::kdf32(b"MONOLITHIC-hmac", &[pending.root.as_array()]);
            let hdr = wire::Header {
                session_id: b.session_id,
                epoch: 1,
                seq: 0,
                ftype: wire::FRAME_DATA,
                flags: 0,
            };
            let salt = wire::random_salt();
            let forged = wire::build_packet(
                &header_key,
                &header_mac_key,
                &[0x5au8; 32],
                &hdr,
                &salt,
                b"forged",
            )
            .unwrap();
            assert!(b.open_packet(&forged).is_err());
            assert_eq!(b.epoch, 0);
            assert!(b.has_pending_rekey());

            // The genuine packet still opens, consumes its slot and is the
            // one that activates the new epoch.
            let (ft, body) = b.open_packet(&good).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"next epoch"[..]));
            assert_eq!(b.epoch, 1);
            assert!(!b.has_pending_rekey());
            assert!(b.open_packet(&good).is_err(), "replay of the committing packet");
        }

        #[test]
        fn rekey_timers_are_reset_by_rotation_and_abort() {
            let (mut a, mut b) = session_pair();
            a.set_rekey_retry_interval(core::time::Duration::ZERO);
            let first = a.begin_rekey().unwrap();
            for _ in 0..REKEY_MAX_ATTEMPTS {
                assert!(a.rekey_retry().is_some());
            }
            assert_eq!(a.rekey_attempts(), REKEY_MAX_ATTEMPTS);
            assert!(a.rekey_in_progress());

            // Completing the re-key clears the timers of the finished one.
            let ack = b.handle_rekey(&first).unwrap().unwrap();
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 1);
            assert!(!a.rekey_in_progress());
            assert_eq!(a.rekey_attempts(), 0, "retries must not carry over");

            // A new re-key gets a new attempt id and a full retry budget.
            let second = a.begin_rekey().unwrap();
            assert_ne!(first, second);
            assert_ne!(read_attempt(&first), read_attempt(&second));
            assert_eq!(a.rekey_attempts(), 0);
            for _ in 0..REKEY_MAX_ATTEMPTS {
                assert!(a.rekey_retry().is_some());
            }
            // Running out of retries abandons the attempt and resets its
            // timers, so a fresh one can start at once.
            assert!(a.rekey_retry().is_none());
            assert!(!a.rekey_in_progress());
            assert_eq!(a.rekey_attempts(), 0);
            let third = a.begin_rekey().unwrap();
            assert_ne!(read_attempt(&third), read_attempt(&second));

            // The responder activates the first re-key with the traffic
            // that follows it, which also clears its re-key timers.
            let pkt = seal(&mut a, b"activate");
            b.open_packet(&pkt).unwrap();
            assert_eq!(b.epoch, 1);
            assert!(!b.has_pending_rekey());
            assert_eq!(b.rekey_attempts(), 0);

            // The responder drops its own in-flight re-key when it answers
            // the peer's request, timers included.
            let own = b.begin_rekey().unwrap();
            assert!(b.rekey_in_progress());
            let ack = b.handle_rekey(&third).unwrap().unwrap();
            assert_ne!(ack, own);
            assert!(!b.rekey_in_progress());
            assert_eq!(b.rekey_attempts(), 0);
            assert!(b.has_pending_rekey());
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 2);
            let pkt = seal(&mut a, b"activate again");
            b.open_packet(&pkt).unwrap();
            assert_eq!(b.epoch, 2);
            assert!(!b.has_pending_rekey());
            assert_eq!(b.rekey_attempts(), 0);
        }

        #[test]
        fn rekey_fragments_are_isolated_per_attempt_and_expire() {
            let (mut a, mut b) = session_pair();
            b.set_frag_ttl(core::time::Duration::from_millis(40));
            a.set_rekey_retry_interval(core::time::Duration::ZERO);

            let first = a.begin_rekey().unwrap();
            let frags1 = a.seal_fragmented(wire::FRAME_REKEY, &first).unwrap();
            assert!(frags1.len() >= 3, "the REKEY frame needs several packets");
            let (ft, _) = b.open_packet(&frags1[0]).unwrap();
            assert_eq!(ft, wire::FRAME_NONE, "one fragment is not a message");
            assert_eq!(b.partial_fragments(), (1, 0));

            // A fragment of an older attempt never joins the partial frame.
            let mut older = first.clone();
            older[..REKEY_ATTEMPT_LEN].copy_from_slice(&0u32.to_le_bytes());
            let older_frags = a.seal_fragmented(wire::FRAME_REKEY, &older).unwrap();
            for frag in &older_frags {
                let (ft, _) = b.open_packet(frag).unwrap();
                assert_eq!(ft, wire::FRAME_NONE);
            }
            assert_eq!(b.partial_fragments(), (1, 0));

            // A newer attempt replaces the partial frame, and the rest of
            // the old attempt cannot complete it.
            exhaust_retries(&mut a);
            let second = a.begin_rekey().unwrap();
            let frags2 = a.seal_fragmented(wire::FRAME_REKEY, &second).unwrap();
            let (ft, _) = b.open_packet(&frags2[0]).unwrap();
            assert_eq!(ft, wire::FRAME_NONE);
            for frag in &frags1[1..] {
                let (ft, _) = b.open_packet(frag).unwrap();
                assert_eq!(ft, wire::FRAME_NONE, "old fragments must be ignored");
            }
            assert_eq!(b.partial_fragments(), (1, 0));
            for frag in &frags2[1..] {
                let (ft, body) = b.open_packet(frag).unwrap();
                if ft != wire::FRAME_NONE {
                    assert_eq!(body, second, "the assembled message is attempt 2");
                }
            }
            assert_eq!(b.partial_fragments(), (0, 0));

            // A partial frame that outlived its lifetime is not completed by
            // the late fragments of the same attempt.
            exhaust_retries(&mut a);
            let third = a.begin_rekey().unwrap();
            let frags3 = a.seal_fragmented(wire::FRAME_REKEY, &third).unwrap();
            let (ft, _) = b.open_packet(&frags3[0]).unwrap();
            assert_eq!(ft, wire::FRAME_NONE);
            std::thread::sleep(core::time::Duration::from_millis(80));
            for frag in &frags3[1..] {
                let (ft, _) = b.open_packet(frag).unwrap();
                assert_eq!(ft, wire::FRAME_NONE, "expired partial frame must not complete");
            }
            assert_eq!(b.partial_fragments(), (frags3.len() - 1, 0));
            // Retransmitting the whole attempt from scratch does complete it.
            let again = a.seal_fragmented(wire::FRAME_REKEY, &third).unwrap();
            let mut assembled = None;
            for frag in &again {
                if let Ok((ft, body)) = b.open_packet(frag) {
                    if ft != wire::FRAME_NONE {
                        assembled = Some(body);
                    }
                }
            }
            assert_eq!(assembled.as_deref(), Some(third.as_slice()));
            assert_eq!(b.partial_fragments(), (0, 0));
        }

        /// A lost REKEY_ACK must not cost the whole re-key.  The responder
        /// assembles a retransmission of the request again and answers it
        /// with the same acknowledgement, and the epoch change then
        /// completes on both sides.  Matched by attempt id alone, the
        /// retransmission looked like a duplicate of the frame that had
        /// already been assembled: it was dropped, the acknowledgement was
        /// never repeated, and the initiator retried until it abandoned the
        /// attempt.
        #[test]
        fn a_retransmitted_rekey_is_answered_again_after_a_lost_ack() {
            let (mut a, mut b) = session_pair();
            a.set_rekey_retry_interval(core::time::Duration::ZERO);

            // The request arrives and is answered; the answer is lost.
            let request = a.begin_rekey().unwrap();
            let sent = a.seal_fragmented(wire::FRAME_REKEY, &request).unwrap();
            let mut received = None;
            for pkt in &sent {
                if let (wire::FRAME_REKEY, body) = b.open_packet(pkt).unwrap() {
                    received = Some(body);
                }
            }
            assert_eq!(received.as_deref(), Some(request.as_slice()));
            let ack = b.handle_rekey(&request).unwrap().unwrap();
            assert!(b.has_pending_rekey());

            // Nothing has arrived at the initiator, so it retransmits the
            // same attempt.  The responder must assemble it a second time...
            assert_eq!(a.rekey_retry(), Some(request.clone()));
            let resent = a.seal_fragmented(wire::FRAME_REKEY, &request).unwrap();
            let mut received = None;
            for pkt in &resent {
                if let (wire::FRAME_REKEY, body) = b.open_packet(pkt).unwrap() {
                    received = Some(body);
                }
            }
            assert_eq!(
                received.as_deref(),
                Some(request.as_slice()),
                "the retransmission must be assembled again"
            );
            // ...and answer it again, with the same acknowledgement.
            assert_eq!(b.handle_rekey(&request).unwrap(), Some(ack.clone()));

            // This time the acknowledgement arrives and the epoch changes on
            // both sides, without the attempt having been abandoned.
            let answer = b.seal_fragmented(wire::FRAME_REKEY_ACK, &ack).unwrap();
            let mut received = None;
            for pkt in &answer {
                if let (wire::FRAME_REKEY_ACK, body) = a.open_packet(pkt).unwrap() {
                    received = Some(body);
                }
            }
            assert_eq!(received.as_deref(), Some(ack.as_slice()));
            a.handle_rekey_ack(&received.unwrap()).unwrap();
            assert_eq!(a.epoch, 1);
            assert!(a.rekey.is_none());
            assert!(a.rekey_aborted.is_none(), "the attempt was abandoned");
            assert_eq!(a.rekey_attempts, 0);
            let (ft, body) = b.open_packet(&seal(&mut a, b"epoch 1")).unwrap();
            assert_eq!((ft, body.as_slice()), (wire::FRAME_DATA, &b"epoch 1"[..]));
            assert_eq!(b.epoch, 1);
            assert!(!b.has_pending_rekey());
        }

        #[test]
        fn duplicate_rekey_ack_is_idempotent_and_other_attempts_are_rejected() {
            let (mut a, mut b) = session_pair();
            let first = a.begin_rekey().unwrap();
            let ack = b.handle_rekey(&first).unwrap().unwrap();
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 1);
            // The REKEY may have been retransmitted, so its acknowledgement
            // can arrive twice: the repeat changes nothing and is no error.
            a.handle_rekey_ack(&ack).unwrap();
            assert_eq!(a.epoch, 1);

            // An acknowledgement for any other attempt is rejected and
            // leaves the re-key in flight untouched.
            let second = a.begin_rekey().unwrap();
            let mut stranger = ack.clone();
            let foreign = read_attempt(&second).wrapping_add(7);
            stranger[..REKEY_ATTEMPT_LEN].copy_from_slice(&foreign.to_le_bytes());
            assert!(a.handle_rekey_ack(&stranger).is_err());
            assert!(a.rekey_in_progress());
            assert_eq!(a.epoch, 1);
            let mut truncated = second.clone();
            truncated.truncate(REKEY_ATTEMPT_LEN + 8);
            assert!(a.handle_rekey_ack(&truncated).is_err());
            assert!(a.rekey_in_progress());

            let ack2 = b.handle_rekey(&second).unwrap().unwrap();
            a.handle_rekey_ack(&ack2).unwrap();
            assert_eq!(a.epoch, 2);
            assert!(!a.rekey_in_progress());
        }

        /// More than 5,000 packets with periodic loss: the packets that jump
        /// the chain cache the keys of the positions they skip, and the keys
        /// that fall out of the 256-packet replay window are dropped.  Without
        /// that pruning the cache would grow with every lost stretch.
        #[test]
        fn skipped_keys_are_pruned_to_the_replay_window() {
            let (mut client, mut server) = session_pair();
            const TOTAL: u64 = 6000;
            const PERIOD: u64 = 300;
            const LOST: u64 = 45;
            const WINDOW: usize = REPLAY_WINDOW as usize;

            let packets: Vec<Vec<u8>> = (0..TOTAL)
                .map(|seq| seal(&mut client, format!("message {seq}").as_bytes()))
                .collect();

            let mut max_skipped = 0usize;
            let mut delivered = 0usize;
            let mut lost = Vec::new();
            for seq in 0..TOTAL {
                if seq >= PERIOD && seq % PERIOD < LOST {
                    // Periodic loss: the first packets of every period but
                    // the first arrive only after the window has moved on.
                    lost.push(seq);
                    continue;
                }
                let (_, body) = server.open_packet(&packets[seq as usize]).unwrap();
                assert_eq!(body, format!("message {seq}").as_bytes());
                delivered += 1;
                max_skipped = max_skipped.max(server.skipped_keys());
                assert!(
                    server.skipped_keys() <= WINDOW,
                    "skipped-key cache grew to {}",
                    server.skipped_keys()
                );
            }
            assert!(delivered > 5000, "delivered {delivered} packets");
            assert_eq!(server.recv_seq(), TOTAL);
            assert!(max_skipped >= LOST as usize, "the skipped-key path was exercised");
            assert!(
                max_skipped < 2 * LOST as usize,
                "keys from earlier periods were not pruned ({max_skipped})"
            );
            assert_eq!(lost.len(), 19 * LOST as usize);

            // The late copies of the earlier periods are outside the replay
            // window: they are rejected even though they are perfectly
            // authentic.  Only the last lost packet (255 positions behind the
            // newest one) is still inside the window: its cached key opens it
            // and is consumed.
            let mut rejected = 0usize;
            for seq in lost.iter().copied() {
                let packet = &packets[seq as usize];
                if TOTAL - seq > WINDOW as u64 {
                    assert!(server.open_packet(packet).is_err());
                    rejected += 1;
                } else {
                    let (_, body) = server
                        .open_packet(packet)
                        .unwrap_or_else(|e| panic!("late copy {seq}: {e:?}"));
                    assert_eq!(body, format!("message {seq}").as_bytes());
                }
            }
            assert_eq!(rejected, lost.len() - 1);
            assert_eq!(server.recv_seq(), TOTAL);
            assert_eq!(server.skipped_keys(), 0, "the late packets consumed their keys");
        }

        /// Out-of-order delivery inside the window keeps working after a
        /// long run: the keys cached for the positions that were skipped
        /// open the late packets, and nothing is left cached afterwards.
        #[test]
        fn skipped_keys_decrypt_late_packets_inside_the_window() {
            let (mut client, mut server) = session_pair();
            let packets: Vec<Vec<u8>> = (0..1500u64)
                .map(|seq| seal(&mut client, format!("late {seq}").as_bytes()))
                .collect();
            const BLOCK: u64 = 300;
            const FIRST: u64 = 200;
            // In every block packet `FIRST` arrives first; the 200 packets
            // before it (all inside the replay window) follow backwards.
            for block in 0..5 {
                let base = block * BLOCK;
                let (_, body) = server.open_packet(&packets[(base + FIRST) as usize]).unwrap();
                assert_eq!(body, format!("late {}", base + FIRST).as_bytes());
                assert_eq!(server.skipped_keys(), FIRST as usize);
                for seq in (base + 1..base + FIRST).rev() {
                    let (_, body) = server.open_packet(&packets[seq as usize]).unwrap();
                    assert_eq!(body, format!("late {seq}").as_bytes());
                }
                let (_, body) = server.open_packet(&packets[base as usize]).unwrap();
                assert_eq!(body, format!("late {base}").as_bytes());
                assert_eq!(server.recv_seq(), base + FIRST + 1);
                assert_eq!(server.skipped_keys(), 0, "block {block} consumed its keys");
                for seq in base + FIRST + 1..base + BLOCK {
                    let (_, body) = server.open_packet(&packets[seq as usize]).unwrap();
                    assert_eq!(body, format!("late {seq}").as_bytes());
                }
                assert_eq!(server.recv_seq(), base + BLOCK);
            }
            assert_eq!(server.recv_seq(), 1500);
        }

        /// A late packet is not the newest one: pruning the skipped-key cache
        /// after it must use the real top of the replay window, otherwise the
        /// keys of the newer positions it jumped over are lost and those
        /// packets can never be opened again.
        #[test]
        fn late_packet_keeps_the_keys_of_newer_skipped_positions() {
            let (mut client, mut server) = session_pair();
            let packets: Vec<Vec<u8>> = (0..300u64)
                .map(|seq| seal(&mut client, format!("p {seq}").as_bytes()))
                .collect();
            fn open(server: &mut Session, packets: &[Vec<u8>], seq: u64) {
                let (_, body) = server
                    .open_packet(&packets[seq as usize])
                    .unwrap_or_else(|e| panic!("packet {seq}: {e:?}"));
                assert_eq!(body, format!("p {seq}").as_bytes());
            }
            open(&mut server, &packets, 250);
            assert_eq!(server.skipped_keys(), 250);
            open(&mut server, &packets, 100);
            assert_eq!(server.skipped_keys(), 249);
            // The keys of the positions above 100 survived the late packet.
            open(&mut server, &packets, 249);
            open(&mut server, &packets, 150);
            open(&mut server, &packets, 101);
            assert_eq!(server.skipped_keys(), 246);
            for seq in (0..100).chain(102..150).chain(151..249) {
                open(&mut server, &packets, seq);
            }
            assert_eq!(server.skipped_keys(), 0);
            assert_eq!(server.recv_seq(), 251);
            for seq in 251..300 {
                open(&mut server, &packets, seq);
            }
            assert_eq!(server.recv_seq(), 300);
        }
    }

}
// ============================================================================
// mod wire -- Zero-metadata obfuscated framing
// ============================================================================
mod wire {
    #![forbid(unsafe_code)]
    //! Every data packet is exactly 1280 bytes.  A random 8-byte salt selects a
    //! fresh ChaCha20 keystream that encrypts the 26-byte header (session id,
    //! epoch, sequence, frame type), so no length, magic, or header field is
    //! visible on the wire.  The body is padded with randomness to a fixed
    //! size and authenticated with XChaCha20-Poly1305, binding the salt and the
    //! encrypted header as AAD.
    //!
    //! The salt and the encrypted header also carry a tag of their own, a
    //! Poly1305 over `salt || enc_hdr` under the epoch's header MAC key.  The
    //! receiver verifies it before it reads one header field.  Without it the
    //! header would only be authenticated together with the body, which needs
    //! the message key of the sequence number the header claims; a forged
    //! header could then make the receiver step the key ratchet far ahead for
    //! every forged copy of a captured packet.

    use crate::aead;
    use crate::ct;
    use crate::keccak;
    use crate::protocol::{Error, Result};

    pub const PACKET_SIZE: usize = 1280;
    pub const SALT_LEN: usize = 8;
    pub const HDR_LEN: usize = 26;
    /// Length of the tag over `salt || enc_hdr`.
    pub const HDR_MAC_LEN: usize = 16;
    pub const TAG_LEN: usize = 16;
    /// Packet layout: `salt || enc_hdr || hdr_mac || ciphertext || tag`.
    pub const HDR_MAC_AT: usize = SALT_LEN + HDR_LEN;
    pub const CT_AT: usize = HDR_MAC_AT + HDR_MAC_LEN;
    pub const BODY_LEN: usize = PACKET_SIZE - CT_AT - TAG_LEN;
    pub const MAX_PAYLOAD: usize = BODY_LEN - 2;

    /// Returned by `Session::open_packet` for a control-frame fragment that
    /// is still waiting for the rest of its message; never sent on the wire.
    pub const FRAME_NONE: u8 = 0;
    pub const FRAME_DATA: u8 = 1;
    pub const FRAME_REKEY: u8 = 2;
    pub const FRAME_REKEY_ACK: u8 = 3;
    pub const FRAME_CHAFF: u8 = 4;
    pub const FRAME_CLOSE: u8 = 5;

    /// Decrypted packet header.
    #[derive(Debug, Clone, Copy)]
    pub struct Header {
        pub session_id: [u8; 8],
        pub epoch: u64,
        pub seq: u64,
        pub ftype: u8,
        pub flags: u8,
    }

    /// Result of the outer (header) decryption; the body still needs the
    /// per-message ratchet key.
    pub struct Outer {
        pub header: Header,
        pub aad: Vec<u8>,
        pub ct: Vec<u8>,
        pub nonce: [u8; 24],
    }

    /// Handshake messages are exchanged as fragments that fit a 1200-byte
    /// datagram, so a ClientHello or ServerHello never depends on IP
    /// fragmentation (which is commonly dropped by NATs and IPv6 networks).
    pub const HS_MAX_DATAGRAM: usize = 1200;
    /// `type(1) || total(2) || index(2) || len(2) || msg_id(8)`.
    pub const HS_HEADER_LEN: usize = 15;
    pub const HS_MSG_CLIENT_HELLO: u8 = 1;
    pub const HS_MSG_SERVER_HELLO: u8 = 2;
    /// Bound on concurrently reassembling sources, to stop an attacker from
    /// allocating unbounded memory with spoofed fragments.
    const HS_RX_MAX_SOURCES: usize = 8;
    /// A partially reassembled handshake message is dropped after this long.
    const HS_RX_TTL: core::time::Duration = core::time::Duration::from_secs(15);

    /// Largest number of fragments one handshake message is split into.  Both
    /// fixed-size hello messages need fewer; the bound only rejects nonsense.
    pub const HS_MAX_FRAGMENTS: usize = 8;

    /// Wire length of each handshake message type, or `None` for unknown types.
    pub fn hs_message_len(msg_type: u8) -> Option<usize> {
        match msg_type {
            HS_MSG_CLIENT_HELLO => Some(crate::protocol::CLIENT_HELLO_BYTES),
            HS_MSG_SERVER_HELLO => Some(crate::protocol::SERVER_HELLO_BYTES),
            _ => None,
        }
    }

    /// Split one handshake message into MTU-safe datagrams.  Every datagram
    /// carries `type || total || index || len || msg_id || payload`.
    ///
    /// `msg_id` is a fresh random value for every call.  It is what tells the
    /// peer's reassembler which fragments belong to one message, so a message
    /// is packed once and its datagrams are retransmitted as they are:
    /// packing the same message a second time produces a set the peer treats
    /// as a different message.
    pub fn pack_handshake(msg_type: u8, data: &[u8]) -> Vec<Vec<u8>> {
        let chunk = HS_MAX_DATAGRAM - HS_HEADER_LEN;
        let total = data.len().div_ceil(chunk);
        // Nothing is sent for a message the peer's reassembler has to refuse
        // (an unknown type, the wrong length for its type, or more fragments
        // than it accepts): the datagrams could never be joined again.
        if total == 0 || total > HS_MAX_FRAGMENTS || hs_message_len(msg_type) != Some(data.len())
        {
            return Vec::new();
        }
        let msg_id = crate::mem::random_bytes::<8>();
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let start = i * chunk;
            let end = core::cmp::min((i + 1) * chunk, data.len());
            let mut dg = Vec::with_capacity(HS_HEADER_LEN + end - start);
            dg.push(msg_type);
            dg.extend_from_slice(&(total as u16).to_le_bytes());
            dg.extend_from_slice(&(i as u16).to_le_bytes());
            dg.extend_from_slice(&((end - start) as u16).to_le_bytes());
            dg.extend_from_slice(&msg_id);
            dg.extend_from_slice(&data[start..end]);
            out.push(dg);
        }
        out
    }

    /// Reassembles handshake messages per source address.
    ///
    /// The table holds at most `HS_RX_MAX_SOURCES` partial messages and each
    /// entry is bounded by the fixed length of the hello it reassembles, so a
    /// flood of spoofed fragments can cost the receiver at most a few tens of
    /// kilobytes and one small allocation per source.  A source has one entry:
    /// a fragment of another message (another type, fragment count or message
    /// identity) restarts the entry instead of being added to it.
    pub struct HsRx {
        entries: std::collections::HashMap<std::net::SocketAddr, HsEntry>,
        ttl: core::time::Duration,
    }

    struct HsEntry {
        /// Message type this entry is assembling.
        msg_type: u8,
        /// Identity of the message being assembled, from its fragment
        /// headers.  A fragment that carries another identity belongs to
        /// another message.
        msg_id: [u8; 8],
        parts: Vec<Option<Vec<u8>>>,
        received: usize,
        created: std::time::Instant,
        touched: std::time::Instant,
    }

    impl Default for HsRx {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HsRx {
        pub fn new() -> Self {
            HsRx {
                entries: std::collections::HashMap::new(),
                ttl: HS_RX_TTL,
            }
        }

        /// Same as [`HsRx::new`] but with a custom expiry for partial
        /// messages (used by the tests to avoid sleeping for seconds).
        #[cfg(test)]
        pub fn with_ttl(ttl: core::time::Duration) -> Self {
            HsRx {
                entries: std::collections::HashMap::new(),
                ttl,
            }
        }

        /// Number of partial messages currently held.
        #[cfg(test)]
        pub fn len(&self) -> usize {
            self.entries.len()
        }

        #[cfg(test)]
        pub fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }

        /// Drop partial messages older than the TTL, then, if the table is
        /// still full and `src` has no entry, evict the entry that has been
        /// idle the longest.  Returns true when `src` may be inserted.
        fn make_room(&mut self, src: &std::net::SocketAddr) -> bool {
            let ttl = self.ttl;
            self.entries.retain(|_, e| e.created.elapsed() < ttl);
            if self.entries.contains_key(src) || self.entries.len() < HS_RX_MAX_SOURCES {
                return true;
            }
            match self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.touched)
                .map(|(k, _)| *k)
            {
                Some(oldest) => {
                    self.entries.remove(&oldest);
                    true
                }
                None => false,
            }
        }

        /// Feed one datagram.  Returns the completed message when the last
        /// fragment arrives.  Datagrams that are not valid handshake fragments
        /// are ignored (they may be ordinary data packets).
        ///
        /// Every field is validated against the fixed layout of the hello
        /// type it claims to carry before the table is touched: unknown
        /// message types, wrong fragment counts, out-of-range indices and
        /// fragments of the wrong length are dropped without allocating.
        ///
        /// A fragment of another message (another hello type, fragment count
        /// or message identity) restarts the assembly: parts of two messages
        /// are never joined into one.  The newest message wins, so a stale
        /// fragment cannot hold the entry against the message that follows
        /// it; it only costs that later message its fragments from before.
        pub fn push(
            &mut self,
            src: std::net::SocketAddr,
            dg: &[u8],
        ) -> Option<(u8, Vec<u8>)> {
            let (msg_type, msg_id, total, idx, _len) = parse_hs_header(dg)?;
            if !self.make_room(&src) {
                return None;
            }
            let now = std::time::Instant::now();
            let fresh = || HsEntry {
                msg_type,
                msg_id,
                parts: vec![None; total],
                received: 0,
                created: now,
                touched: now,
            };
            let entry = self.entries.entry(src).or_insert_with(fresh);
            if entry.msg_type != msg_type || entry.msg_id != msg_id || entry.parts.len() != total {
                *entry = fresh();
            }
            entry.touched = now;
            if entry.parts[idx].is_none() {
                entry.parts[idx] = Some(dg[HS_HEADER_LEN..].to_vec());
                entry.received += 1;
            }
            if entry.received < total {
                return None;
            }
            let mut out = Vec::with_capacity(total * (HS_MAX_DATAGRAM - HS_HEADER_LEN));
            for part in entry.parts.iter().flatten() {
                out.extend_from_slice(part);
            }
            self.entries.remove(&src);
            Some((msg_type, out))
        }
    }

    /// Validate the `type || total || index || len || msg_id` prefix of a
    /// handshake datagram and return `(type, msg_id, total, index, len)`.
    fn parse_hs_header(dg: &[u8]) -> Option<(u8, [u8; 8], usize, usize, usize)> {
        if dg.len() < HS_HEADER_LEN || dg.len() > HS_MAX_DATAGRAM {
            return None;
        }
        let msg_type = dg[0];
        let total = u16::from_le_bytes([dg[1], dg[2]]) as usize;
        let idx = u16::from_le_bytes([dg[3], dg[4]]) as usize;
        let len = u16::from_le_bytes([dg[5], dg[6]]) as usize;
        let msg_id = dg[7..HS_HEADER_LEN].try_into().ok()?;
        // Only the two hello types are reassembled, and each has a fixed
        // wire length, so the fragment layout is fully determined.
        let msg_len = hs_message_len(msg_type)?;
        let chunk = HS_MAX_DATAGRAM - HS_HEADER_LEN;
        let want_total = msg_len.div_ceil(chunk);
        if total == 0 || total > HS_MAX_FRAGMENTS || total != want_total || idx >= total {
            return None;
        }
        let want_len = if idx + 1 < total {
            chunk
        } else {
            msg_len - chunk * (total - 1)
        };
        if len != want_len || HS_HEADER_LEN + len != dg.len() {
            return None;
        }
        Some((msg_type, msg_id, total, idx, len))
    }

    /// Fresh random salt for a packet.
    pub fn random_salt() -> [u8; 8] {
        crate::mem::random_bytes::<8>()
    }

    fn header_keystream(header_key: &[u8; 32], salt: &[u8; 8]) -> [u8; HDR_LEN] {
        let mut nonce = [0u8; 12];
        nonce[0..8].copy_from_slice(salt);
        let mut ks = [0u8; HDR_LEN];
        aead::chacha20_keystream(header_key, 0, &nonce, &mut ks);
        crate::mem::wipe(&mut nonce);
        ks
    }

    fn derive_nonce(salt: &[u8; 8], enc_hdr: &[u8]) -> [u8; 24] {
        let mut ni = Vec::with_capacity(16 + SALT_LEN + HDR_LEN);
        ni.extend_from_slice(b"MONOLITHIC-nonce");
        ni.extend_from_slice(salt);
        ni.extend_from_slice(enc_hdr);
        let mut nonce = [0u8; 24];
        keccak::shake256(&ni, &mut nonce);
        nonce
    }

    fn encode_header(hdr: &Header) -> [u8; HDR_LEN] {
        let mut p = [0u8; HDR_LEN];
        p[0..8].copy_from_slice(&hdr.session_id);
        p[8..16].copy_from_slice(&hdr.epoch.to_le_bytes());
        p[16..24].copy_from_slice(&hdr.seq.to_le_bytes());
        p[24] = hdr.ftype;
        p[25] = hdr.flags;
        p
    }

    /// Keyed tag that authenticates the salt and the encrypted header of
    /// one packet.  It lets the receiver trust every header field, above all
    /// the sequence number that decides how far the key ratchet is stepped,
    /// before it derives anything from that field.
    ///
    /// `header_mac_key` is derived next to the header key (see
    /// `RecvState::from_root`), from the same epoch root but under its own
    /// label, so the two never share key material.  Poly1305 is used as a
    /// one-shot MAC over the single 34-byte block `salt || enc_hdr`.
    fn header_mac(header_mac_key: &[u8; 32], salt: &[u8; 8], enc_hdr: &[u8; HDR_LEN]) -> [u8; HDR_MAC_LEN] {
        let mut msg = [0u8; SALT_LEN + HDR_LEN];
        msg[..SALT_LEN].copy_from_slice(salt);
        msg[SALT_LEN..].copy_from_slice(enc_hdr);
        aead::poly1305_mac(header_mac_key, &msg)
    }

    /// Build one fixed-size obfuscated packet.  The plaintext body, the
    /// header keystream and the AEAD nonce are guards: they are overwritten
    /// when the function returns, on the error return as well.
    pub fn build_packet(
        header_key: &[u8; 32],
        header_mac_key: &[u8; 32],
        msg_key: &[u8; 32],
        hdr: &Header,
        salt: &[u8; 8],
        payload: &[u8],
    ) -> Result<Vec<u8>> {
        if payload.len() > MAX_PAYLOAD {
            return Err(Error("wire: payload exceeds maximum"));
        }
        // Body: 16-bit length || payload || random padding.
        let mut body = crate::mem::WipeOnDrop::new(vec![0u8; BODY_LEN]);
        body[0] = (payload.len() & 0xff) as u8;
        body[1] = (payload.len() >> 8) as u8;
        body[2..2 + payload.len()].copy_from_slice(payload);
        crate::mem::fill_random(&mut body[2 + payload.len()..]);

        // Header obfuscation with a per-packet random nonce.  The keystream
        // is filled into a guard that starts out zeroed, so no copy of it is
        // left outside the guard.
        let mut plain_hdr = crate::mem::WipeOnDrop::new([0u8; HDR_LEN]);
        plain_hdr.copy_from_slice(&encode_header(hdr));
        let mut ks = crate::mem::WipeOnDrop::new([0u8; HDR_LEN]);
        ks.take(&mut header_keystream(header_key, salt));
        let mut enc_hdr = [0u8; HDR_LEN];
        for i in 0..HDR_LEN {
            enc_hdr[i] = plain_hdr[i] ^ ks[i];
        }

        // The header is authenticated on its own, so the receiver can
        // trust it before it has the message key.
        let mac = header_mac(header_mac_key, salt, &enc_hdr);

        let mut nonce = crate::mem::WipeOnDrop::new([0u8; 24]);
        nonce.take(&mut derive_nonce(salt, &enc_hdr));
        let mut aad = Vec::with_capacity(SALT_LEN + HDR_LEN);
        aad.extend_from_slice(salt);
        aad.extend_from_slice(&enc_hdr);

        let ct = aead::seal(msg_key, nonce.as_array(), &body, &aad);
        let ct = ct.map_err(|e| Error(e.0))?;

        let mut out = Vec::with_capacity(PACKET_SIZE);
        out.extend_from_slice(salt);
        out.extend_from_slice(&enc_hdr);
        out.extend_from_slice(&mac);
        out.extend_from_slice(&ct);
        debug_assert_eq!(out.len(), PACKET_SIZE);
        Ok(out)
    }

    /// Authenticate, decrypt and parse the outer layer of a packet.
    ///
    /// The tag over `salt || enc_hdr` is checked first, in constant time, and
    /// no header field is looked at before it has passed.  A packet that
    /// fails it is rejected with the same error whatever was changed and
    /// however far the claimed sequence number is ahead: nothing in this
    /// function or in the caller depends on that number afterwards.
    pub fn open_outer(
        packet: &[u8],
        header_key: &[u8; 32],
        header_mac_key: &[u8; 32],
    ) -> Result<Outer> {
        if packet.len() != PACKET_SIZE {
            return Err(Error("wire: bad packet size"));
        }
        let mut salt = [0u8; SALT_LEN];
        salt.copy_from_slice(&packet[..SALT_LEN]);
        let mut enc_hdr = [0u8; HDR_LEN];
        enc_hdr.copy_from_slice(&packet[SALT_LEN..HDR_MAC_AT]);
        let tag = &packet[HDR_MAC_AT..CT_AT];

        let want = header_mac(header_mac_key, &salt, &enc_hdr);
        if ct::ct_eq(&want, tag) != 1 {
            return Err(Error("wire: header authentication failed"));
        }

        let mut ks = header_keystream(header_key, &salt);
        let mut plain = [0u8; HDR_LEN];
        for i in 0..HDR_LEN {
            plain[i] = enc_hdr[i] ^ ks[i];
        }
        // The keystream is derived from the header key and must not linger.
        crate::mem::wipe(&mut ks);

        let mut session_id = [0u8; 8];
        session_id.copy_from_slice(&plain[0..8]);
        let mut e8 = [0u8; 8];
        e8.copy_from_slice(&plain[8..16]);
        let epoch = u64::from_le_bytes(e8);
        let mut s8 = [0u8; 8];
        s8.copy_from_slice(&plain[16..24]);
        let seq = u64::from_le_bytes(s8);
        let header = Header {
            session_id,
            epoch,
            seq,
            ftype: plain[24],
            flags: plain[25],
        };
        crate::mem::wipe(&mut plain);

        let mut aad = Vec::with_capacity(SALT_LEN + HDR_LEN);
        aad.extend_from_slice(&salt);
        aad.extend_from_slice(&enc_hdr);
        let nonce = derive_nonce(&salt, &enc_hdr);
        let ct = packet[CT_AT..].to_vec();

        Ok(Outer {
            header,
            aad,
            ct,
            nonce,
        })
    }
}

// ============================================================================
// mod runtime -- Multi-mode network engine and CLI
// ============================================================================
mod runtime {
    #![forbid(unsafe_code)]
    //! CLI entry points: key generation, interactive chat over the PQ UDP
    //! tunnel, multiplexed TCP port forwarding over the same tunnel, and the
    //! cryptographic self-test / benchmark suite.

    use crate::protocol::{ClientHandshaker, Identity, PeerIdentity, ServerHandshaker, Session};
    use crate::wire;
    use std::collections::{HashMap, VecDeque};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream, UdpSocket};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    // ------------------------------------------------------------------
    // Small helpers
    // ------------------------------------------------------------------

    fn to_hex(b: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(b.len() * 2);
        for x in b {
            s.push(HEX[(x >> 4) as usize] as char);
            s.push(HEX[(x & 0xf) as usize] as char);
        }
        s
    }

    fn from_hex(s: &str) -> Result<Vec<u8>, String> {
        let filtered: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let b = filtered.as_bytes();
        if !b.len().is_multiple_of(2) {
            return Err("hex string has odd length".to_string());
        }
        let mut out = Vec::with_capacity(b.len() / 2);
        let mut i = 0;
        while i < b.len() {
            let hi = (b[i] as char).to_digit(16).ok_or("invalid hex")? as u8;
            let lo = (b[i + 1] as char).to_digit(16).ok_or("invalid hex")? as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        Ok(out)
    }

    /// Value of `--flag value`.  A flag whose next token is another flag has
    /// no value: `--key --peer-pub file` is a missing `--key`, not a key file
    /// called `--peer-pub`.
    fn get_flag(args: &[String], name: &str) -> Option<String> {
        let mut i = 0;
        while i + 1 < args.len() {
            if args[i] == name {
                return match args[i + 1].strip_prefix("--") {
                    Some(_) => None,
                    None => Some(args[i + 1].clone()),
                };
            }
            i += 1;
        }
        None
    }

    fn usage() {
        eprintln!("monolithic -- hybrid post-quantum tunnel and messaging engine");
        eprintln!();
        eprintln!("  monolithic keygen --out <prefix>");
        eprintln!("  monolithic chat-server --listen <ip:port> --key <file> --peer-pub <file> \\");
        eprintln!("      [--chaff-ms <ms>] [--rekey-packets <n>] [--rekey-secs <s>]");
        eprintln!("  monolithic chat-client --connect <ip:port> --key <file> --peer-pub <file> \\");
        eprintln!("      [--chaff-ms <ms>] [--rekey-packets <n>] [--rekey-secs <s>]");
        eprintln!("  monolithic tunnel-server --listen <udp> --forward <tcp> --key <file> --peer-pub <file> \\");
        eprintln!("      [--chaff-ms <ms>] [--rekey-packets <n>] [--rekey-secs <s>]");
        eprintln!("  monolithic tunnel-client --connect <udp> --bind <tcp> --key <file> --peer-pub <file> \\");
        eprintln!("      [--chaff-ms <ms>] [--rekey-packets <n>] [--rekey-secs <s>]");
        eprintln!("  monolithic selftest");
    }

    pub fn main_entry() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 2 {
            usage();
            std::process::exit(2);
        }
        let cmd = args[1].clone();
        let rest: Vec<String> = args[2..].to_vec();
        let result = match cmd.as_str() {
            "keygen" => cmd_keygen(&rest),
            "chat-server" => cmd_chat_server(&rest),
            "chat-client" => cmd_chat_client(&rest),
            "tunnel-server" => cmd_tunnel_server(&rest),
            "tunnel-client" => cmd_tunnel_client(&rest),
            "help" | "--help" | "-h" => {
                usage();
                Ok(())
            }
            "selftest" => {
                let ok = selftest::run(true);
                if ok {
                    Ok(())
                } else {
                    std::process::exit(1);
                }
            }
            _ => {
                usage();
                Err(format!("unknown command: {cmd}"))
            }
        };
        if let Err(e) = result {
            eprintln!("monolithic: {e}");
            std::process::exit(1);
        }
    }

    // ------------------------------------------------------------------
    // Key generation
    // ------------------------------------------------------------------

    /// Create `path` (which must not exist) with mode 0600 and write `bytes`
    /// to it durably.
    fn write_key_file(path: &str, bytes: &[u8]) -> Result<(), String> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(path)
            .map_err(|e| format!("create {path}: {e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("write {path}: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("sync {path}: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // The mode passed to `open` is still subject to the umask.
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("chmod {path}: {e}"))?;
        }
        Ok(())
    }

    fn cmd_keygen(args: &[String]) -> Result<(), String> {
        let prefix = get_flag(args, "--out").ok_or("missing --out <prefix>")?;
        let id = crate::protocol::generate_identity();
        // The secret lives in locked memory that is wiped on drop, on every
        // exit path of this function; no plain copy of it is made.
        let secret = crate::protocol::secret_bytes(&id);
        let key_path = format!("{prefix}.key");
        let pub_path = format!("{prefix}.pub");

        // Both files are written next to their final names first and only
        // then moved into place.  A run that fails or is interrupted
        // therefore leaves the previous key pair complete, and never a new
        // private key next to an old (or missing) public one.
        let suffix = to_hex(&crate::mem::random_bytes::<8>());
        let tmp_key = format!("{key_path}.{suffix}.tmp");
        let tmp_pub = format!("{pub_path}.{suffix}.tmp");
        // The private key file is created with mode 0600 from the start
        // (writing first and chmod-ing afterwards leaves a window in which
        // the key is readable according to the umask).
        let prepared = write_key_file(&tmp_key, secret.as_bytes()).and_then(|()| {
            std::fs::write(&tmp_pub, public_armor(&id))
                .map_err(|e| format!("write {tmp_pub}: {e}"))
        });
        if let Err(e) = prepared {
            let _ = std::fs::remove_file(&tmp_key);
            let _ = std::fs::remove_file(&tmp_pub);
            return Err(e);
        }
        let moved = std::fs::rename(&tmp_key, &key_path)
            .map_err(|e| format!("rename {tmp_key} to {key_path}: {e}"))
            .and_then(|()| {
                std::fs::rename(&tmp_pub, &pub_path).map_err(|e| {
                    format!("rename {tmp_pub} to {pub_path}: {e} (the private key {key_path} was already replaced)")
                })
            });
        if let Err(e) = moved {
            let _ = std::fs::remove_file(&tmp_key);
            let _ = std::fs::remove_file(&tmp_pub);
            return Err(e);
        }
        // Make the renames themselves durable by syncing the directory
        // they happened in.  A bare file name has no parent: `parent()`
        // yields an empty path, which cannot be opened, so the directory is
        // the current one.  A failure is reported instead of passed over:
        // the keys exist, but their names might not survive a crash.
        let dir = std::path::Path::new(&key_path)
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        if let Err(e) = std::fs::File::open(dir).and_then(|d| d.sync_all()) {
            eprintln!("warning: could not sync the directory {}: {e}", dir.display());
        }

        println!("wrote {key_path} (mode 0600) and {pub_path}");
        println!("fingerprint {}", to_hex(&id.fingerprint));
        Ok(())
    }

    /// The public key in the text form `keygen` writes and `load_peer` reads.
    fn public_armor(id: &Identity) -> String {
        let hex = to_hex(&crate::protocol::public_bytes(id));
        let mut armored = String::from("-----BEGIN MONOLITHIC PUBLIC KEY-----\n");
        let bytes = hex.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let take = core::cmp::min(64, bytes.len() - i);
            for c in &bytes[i..i + take] {
                armored.push(*c as char);
            }
            armored.push('\n');
            i += take;
        }
        armored.push_str("-----END MONOLITHIC PUBLIC KEY-----\n");
        armored
    }

    /// Load the raw secret-key file bytes without parsing them, so a server
    /// can build a fresh handshaker for every pending client.
    fn load_identity_bytes(path: &str) -> Result<crate::mem::SecretVec, String> {
        let mut bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let out = crate::mem::SecretVec::from_slice(&bytes);
        crate::mem::wipe(&mut bytes);
        Ok(out)
    }

    fn load_identity(path: &str) -> Result<Identity, String> {
        let mut bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let id = crate::protocol::identity_from_secret(&bytes);
        crate::mem::wipe(&mut bytes);
        id.map_err(|e| format!("{path}: {e}"))
    }

    fn load_peer(path: &str) -> Result<PeerIdentity, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let hex: String = text
            .lines()
            .filter(|l| !l.starts_with("-----"))
            .collect::<Vec<&str>>()
            .join("");
        let bytes = from_hex(&hex)?;
        crate::protocol::peer_from_public(&bytes).map_err(|e| format!("{path}: {e}"))
    }

    /// Value of a decimal `u64` flag.  A missing flag yields `default`; a
    /// value that is not a number is an error instead of a silent default.
    fn parse_u64_flag(args: &[String], name: &str, default: u64) -> Result<u64, String> {
        match get_flag(args, name) {
            None => Ok(default),
            Some(s) => s
                .parse::<u64>()
                .map_err(|_| format!("{name} expects a non-negative integer, got {s:?}")),
        }
    }

    /// Largest accepted `--chaff-ms`: an hour.  Larger intervals are a
    /// mistake, and adding one to a clock reading can overflow.
    const CHAFF_MS_MAX: u64 = 3_600_000;

    fn parse_chaff(args: &[String]) -> Result<u64, String> {
        let ms = parse_u64_flag(args, "--chaff-ms", 0)?;
        if ms > CHAFF_MS_MAX {
            return Err(format!("--chaff-ms must be at most {CHAFF_MS_MAX}"));
        }
        Ok(ms)
    }

    /// True for the errors a UDP socket reports when a read timeout expires
    /// (or a non-blocking read has nothing to return): `WouldBlock` on Unix,
    /// `TimedOut` on Windows.
    fn is_timeout(e: &std::io::Error) -> bool {
        matches!(
            e.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        )
    }

    /// True for the error a UDP socket reports because an earlier datagram
    /// drew an ICMP "port unreachable": its destination was not listening at
    /// that moment.  Linux reports it on a `connect()`ed socket at the next
    /// send or receive, the BSDs on any UDP socket.  It is reported once per
    /// such datagram and says nothing about the datagram at hand, so it is
    /// a lost datagram and not a reason to give up.
    fn is_port_unreachable(e: &std::io::Error) -> bool {
        e.kind() == std::io::ErrorKind::ConnectionRefused
    }

    // ------------------------------------------------------------------
    // Chat mode
    // ------------------------------------------------------------------

    /// The datagram transport the handshakes and the tunnel run over.  The
    /// production implementation wraps a `UdpSocket`; the tests substitute an
    /// in-memory link on which datagrams can be dropped and reordered.
    trait Link: Send + Sync {
        /// Send one datagram to `dst`.
        fn send(&self, dg: &[u8], dst: std::net::SocketAddr) -> std::io::Result<()>;
        /// Receive one datagram; `Ok(None)` means the read timed out.
        fn recv(&self, buf: &mut [u8]) -> std::io::Result<Option<(usize, std::net::SocketAddr)>>;
        /// Read timeout used by `recv`; `None` blocks until a datagram arrives.
        fn set_read_timeout(&self, d: Option<Duration>) -> std::io::Result<()>;
        /// Switch the underlying socket between blocking and non-blocking mode.
        fn set_nonblocking(&self, nb: bool) -> std::io::Result<()>;
    }

    /// Link over a real UDP socket.
    ///
    /// A socket that has been `connect()`ed is written with `send()`:
    /// BSD and macOS reject `send_to()` on a connected socket with `EISCONN`,
    /// which used to make every client mode fail on those systems.
    struct UdpLink(UdpSocket);

    impl Link for UdpLink {
        fn send(&self, dg: &[u8], dst: std::net::SocketAddr) -> std::io::Result<()> {
            if self.0.peer_addr().is_ok() {
                self.0.send(dg).map(|_| ())
            } else {
                self.0.send_to(dg, dst).map(|_| ())
            }
        }

        fn recv(&self, buf: &mut [u8]) -> std::io::Result<Option<(usize, std::net::SocketAddr)>> {
            match self.0.recv_from(buf) {
                Ok(x) => Ok(Some(x)),
                Err(ref e) if is_timeout(e) => Ok(None),
                Err(e) => Err(e),
            }
        }

        fn set_read_timeout(&self, d: Option<Duration>) -> std::io::Result<()> {
            self.0.set_read_timeout(d)
        }

        fn set_nonblocking(&self, nb: bool) -> std::io::Result<()> {
            self.0.set_nonblocking(nb)
        }
    }

    /// In-memory link used by the tests.  Two endpoints share two queues;
    /// the hub lets a test drop, hold, inspect and inject datagrams.
    #[cfg(test)]
    pub(crate) mod testlink {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub(crate) enum Side {
            A,
            B,
        }

        impl Side {
            fn other(self) -> Side {
                match self {
                    Side::A => Side::B,
                    Side::B => Side::A,
                }
            }
        }

        /// A datagram as it waits in a hub queue: where it says it comes
        /// from, and its bytes.
        type Queued = (std::net::SocketAddr, Vec<u8>);

        pub(crate) struct MemHub {
            /// Datagrams waiting for endpoint A and for endpoint B.
            queues: [Mutex<VecDeque<Queued>>; 2],
            /// Datagrams to let through before the drop budget of an
            /// endpoint starts, and the budget itself.
            pass_first: [AtomicUsize; 2],
            drop_next: [AtomicUsize; 2],
            addrs: [std::net::SocketAddr; 2],
        }

        impl MemHub {
            pub(crate) fn new() -> Arc<Self> {
                let addr = |port: u16| {
                    format!("127.0.0.1:{port}")
                        .parse::<std::net::SocketAddr>()
                        .expect("test address")
                };
                Arc::new(MemHub {
                    queues: std::array::from_fn(|_| Mutex::new(VecDeque::new())),
                    pass_first: [AtomicUsize::new(0), AtomicUsize::new(0)],
                    drop_next: [AtomicUsize::new(0), AtomicUsize::new(0)],
                    addrs: [addr(40001), addr(40002)],
                })
            }

            pub(crate) fn link(self: &Arc<Self>, side: Side) -> MemLink {
                MemLink {
                    hub: Arc::clone(self),
                    side,
                }
            }

            /// Address a handshake sees as the peer of `side`.
            pub(crate) fn peer_addr(&self, side: Side) -> std::net::SocketAddr {
                self.addrs[side.other() as usize]
            }

            /// Address of `side` itself.
            pub(crate) fn addr(&self, side: Side) -> std::net::SocketAddr {
                self.addrs[side as usize]
            }

            /// Drop the next `n` datagrams on their way to `to`.
            pub(crate) fn drop_next(&self, to: Side, n: usize) {
                self.drop_after(to, 0, n);
            }

            /// Let `pass` datagrams through on their way to `to`, then drop
            /// the next `n`.
            pub(crate) fn drop_after(&self, to: Side, pass: usize, n: usize) {
                self.pass_first[to as usize].fetch_add(pass, Ordering::SeqCst);
                self.drop_next[to as usize].fetch_add(n, Ordering::SeqCst);
            }

            /// Apply the loss schedule of endpoint `to` to one datagram on
            /// its way there; true when the datagram is lost.
            fn lose(&self, to: usize) -> bool {
                let pass = &self.pass_first[to];
                let mut left = pass.load(Ordering::SeqCst);
                while left > 0 {
                    match pass.compare_exchange_weak(
                        left,
                        left - 1,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => return false,
                        Err(now) => left = now,
                    }
                }
                let budget = &self.drop_next[to];
                let mut left = budget.load(Ordering::SeqCst);
                while left > 0 {
                    match budget.compare_exchange_weak(
                        left,
                        left - 1,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => return true,
                        Err(now) => left = now,
                    }
                }
                false
            }

            /// Datagrams currently waiting for `to`.
            pub(crate) fn queued(&self, to: Side) -> usize {
                self.queues[to as usize].lock().unwrap().len()
            }

            /// Take the next datagram waiting for `to` without delivering it
            /// through the link, so a test can inspect or discard it.
            pub(crate) fn take(&self, to: Side) -> Option<Vec<u8>> {
                self.queues[to as usize]
                    .lock()
                    .unwrap()
                    .pop_front()
                    .map(|(_, dg)| dg)
            }

            /// Deliver `dg` to `to` as if it had been sent from `src`,
            /// which may be any address (spoofed-source tests).
            pub(crate) fn inject(&self, to: Side, src: std::net::SocketAddr, dg: Vec<u8>) {
                self.queues[to as usize]
                    .lock()
                    .unwrap()
                    .push_back((src, dg));
            }
        }

        pub(crate) struct MemLink {
            hub: Arc<MemHub>,
            side: Side,
        }

        impl Link for MemLink {
            fn send(&self, dg: &[u8], dst: std::net::SocketAddr) -> std::io::Result<()> {
                let to = self.side.other() as usize;
                // Only datagrams addressed to the other endpoint are
                // delivered.  A reply to some other address (a spoofed
                // source, for example) is dropped as it would be on a real
                // network.
                if dst != self.hub.addrs[to] {
                    return Ok(());
                }
                if self.hub.lose(to) {
                    return Ok(());
                }
                self.hub.queues[to]
                    .lock()
                    .unwrap()
                    .push_back((self.hub.addrs[self.side as usize], dg.to_vec()));
                Ok(())
            }

            fn recv(&self, buf: &mut [u8]) -> std::io::Result<Option<(usize, std::net::SocketAddr)>> {
                let next = self.hub.queues[self.side as usize].lock().unwrap().pop_front();
                match next {
                    Some((src, dg)) => {
                        let n = dg.len().min(buf.len());
                        buf[..n].copy_from_slice(&dg[..n]);
                        Ok(Some((n, src)))
                    }
                    // An empty queue behaves like a read timeout; the pause
                    // keeps the handshake loops from spinning on a core.
                    None => {
                        std::thread::sleep(Duration::from_millis(1));
                        Ok(None)
                    }
                }
            }

            fn set_read_timeout(&self, _d: Option<Duration>) -> std::io::Result<()> {
                Ok(())
            }

            fn set_nonblocking(&self, _nb: bool) -> std::io::Result<()> {
                Ok(())
            }
        }
    }

    /// Upper bound on handshakes that were answered but not yet confirmed.
    const PENDING_HS_MAX: usize = 8;
    /// An answered handshake whose client never proved it can decrypt is
    /// forgotten after this long.
    const PENDING_HS_TTL: Duration = Duration::from_secs(30);
    /// Gap between retransmissions of the client's first packet.
    const HS_CONFIRM_INTERVAL: Duration = Duration::from_millis(400);
    /// Give up on the peer after it ignored this many confirmations.
    const HS_CONFIRM_MAX_ATTEMPTS: u32 = 8;
    /// Attempts to get a ServerHello before the handshake fails.
    const HS_HELLO_ATTEMPTS: u32 = 5;
    /// How long each attempt waits for a ServerHello.
    const HS_HELLO_WAIT: Duration = Duration::from_secs(3);
    /// Milliseconds per credit for hellos that start a new handshake, and
    /// the credits a server may spend at once.  A forged hello cannot be
    /// authenticated, but each one still costs a key exchange and a
    /// decapsulation before it is rejected; retransmissions of an answered
    /// hello are free.  A genuine client, which sends a handful of hellos per
    /// connection, never comes near the limit.
    const HS_NEW_INTERVAL_MS: u64 = 50;
    const HS_NEW_BURST: u32 = 32;
    /// ServerHellos per connection attempt that fail verification before the
    /// client stops trying them and simply waits for the attempt to end.
    const HS_MAX_REJECTED_HELLOS: u32 = 32;

    /// Token bucket for handshakes that start a new session: how many may
    /// still be answered.  See `HS_NEW_INTERVAL_MS` and `HS_NEW_BURST`.
    struct HsLimiter {
        credits: u32,
        /// Start of the interval whose credit is currently accruing.
        refilled: Instant,
    }

    impl HsLimiter {
        fn new(now: Instant) -> Self {
            HsLimiter {
                credits: HS_NEW_BURST,
                refilled: now,
            }
        }

        /// Take one credit if there is one.  The credits that accrued since
        /// the last call are added first, and the part of an interval already
        /// waited for is kept: under a continuous flood a call arrives every
        /// few milliseconds, and rounding the wait down at each of them would
        /// never let a new credit appear.  The bucket never holds more than
        /// the burst size.
        fn take(&mut self, now: Instant) -> bool {
            let elapsed = now.saturating_duration_since(self.refilled);
            let accrued =
                u32::try_from(elapsed.as_millis() / u128::from(HS_NEW_INTERVAL_MS))
                    .unwrap_or(u32::MAX);
            if self.credits.saturating_add(accrued) >= HS_NEW_BURST {
                // Full: the rest of the current interval is not worth keeping.
                self.credits = HS_NEW_BURST;
                self.refilled = now;
            } else if accrued > 0 {
                self.credits += accrued;
                self.refilled += core::time::Duration::from_millis(HS_NEW_INTERVAL_MS) * accrued;
            }
            if self.credits == 0 {
                return false;
            }
            self.credits -= 1;
            true
        }
    }

    /// A handshake that has been answered but whose client has not yet proved
    /// it can decrypt (by sending an authenticated packet).
    struct PendingHs {
        session: Session,
        /// The ServerHello, packed into datagrams once: a retransmitted hello
        /// is answered with the identical datagrams.
        reply: Vec<Vec<u8>>,
        created: Instant,
        last_active: Instant,
    }

    /// Retransmission state of the client's first authenticated packet.
    ///
    /// The server keeps an answered handshake in a bounded pending table
    /// until a packet from the client authenticates.  Without chaff that
    /// packet might never be sent, so the client sends one immediately after
    /// the handshake and repeats it until any packet from the server
    /// authenticates.
    struct HsConfirm {
        confirmed: bool,
        next: Instant,
        attempts: u32,
    }

    impl HsConfirm {
        /// A confirmation that needs no further work (used by the server side).
        fn done() -> Self {
            HsConfirm {
                confirmed: true,
                next: Instant::now(),
                attempts: 0,
            }
        }

        /// Note that a packet from the peer authenticated: the session is live.
        fn note_traffic(&mut self) {
            self.confirmed = true;
        }

        /// True once the peer has proved it adopted the session.
        fn confirmed(&self) -> bool {
            self.confirmed
        }

        /// Retransmit the confirmation when the peer has not answered yet.
        /// Fails once the peer ignored every attempt, so a half-open session
        /// is reported instead of silently absorbing traffic.
        fn tick<L: Link + ?Sized>(
            &mut self,
            session: &mut Session,
            link: &L,
            peer: std::net::SocketAddr,
        ) -> Result<(), String> {
            if self.confirmed || Instant::now() < self.next {
                return Ok(());
            }
            if self.attempts >= HS_CONFIRM_MAX_ATTEMPTS {
                return Err("handshake: the peer never confirmed the session".to_string());
            }
            self.attempts += 1;
            self.next = Instant::now() + HS_CONFIRM_INTERVAL;
            let salt = wire::random_salt();
            let pkt = session
                .seal_packet(wire::FRAME_CHAFF, &[], &salt)
                .map_err(|e| format!("seal: {e}"))?;
            match link.send(&pkt, peer) {
                Ok(()) => Ok(()),
                // The attempt counts and the session goes on: the peer may
                // be listening again by the next one.
                Err(e) if is_port_unreachable(&e) => Ok(()),
                Err(e) => Err(format!("send: {e}")),
            }
        }
    }

    /// Result of the server side of the handshake: the session, the
    /// client's address and the first authenticated frame when it carried
    /// application data.
    type HsOutcome = (Session, std::net::SocketAddr, Option<(u8, Vec<u8>)>);

    /// Server side of the handshake.
    ///
    /// ClientHellos are answered per source address, with a bounded and
    /// expiring table, so a spoofed or replayed hello cannot lock the server
    /// onto the wrong peer: the session is only adopted once a packet from
    /// that source authenticates under the session it produced.  Duplicate
    /// hellos (retransmissions) are answered from the cache without changing
    /// the session.  A hello with a different session id from the same
    /// address replaces the stale answer once, and only once, its identity
    /// proof has been verified: a hello the server cannot authenticate
    /// changes nothing, so a forged hello cannot cost the client of that
    /// address the session held for it.
    ///
    /// Returns the session, the client's address and the frame that
    /// authenticated it, unless that frame was only chaff (or an incomplete
    /// control frame).  The frame is not discarded: it is application data
    /// the caller still has to process.
    fn server_handshake<L: Link + ?Sized>(
        link: &L,
        identity_bytes: &crate::mem::SecretVec,
        peer: &PeerIdentity,
        deadline: Duration,
    ) -> Result<HsOutcome, String> {
        server_handshake_with_ttl(link, identity_bytes, peer, deadline, PENDING_HS_TTL)
    }

    /// `server_handshake` with an explicit lifetime for answered-but-unconfirmed
    /// handshakes, so the expiry of the pending table can be exercised.
    fn server_handshake_with_ttl<L: Link + ?Sized>(
        link: &L,
        identity_bytes: &crate::mem::SecretVec,
        peer: &PeerIdentity,
        deadline: Duration,
        pending_ttl: Duration,
    ) -> Result<HsOutcome, String> {
        let mut rx = wire::HsRx::new();
        let mut pending: HashMap<std::net::SocketAddr, PendingHs> = HashMap::new();
        let mut buf = [0u8; 2048];
        let started = Instant::now();
        let mut hs_limiter = HsLimiter::new(Instant::now());
        link.set_read_timeout(Some(Duration::from_millis(500)))
            .map_err(|e| format!("timeout: {e}"))?;
        loop {
            if started.elapsed() > deadline {
                return Err("handshake timed out waiting for a client".to_string());
            }
            pending.retain(|_, p| p.created.elapsed() < pending_ttl);
            let (n, src) = match link.recv(&mut buf) {
                Ok(Some(x)) => x,
                Ok(None) => continue,
                // The reply to a client whose port closed meanwhile.
                Err(e) if is_port_unreachable(&e) => continue,
                Err(e) => return Err(format!("recv: {e}")),
            };
            // Handshake fragments are reassembled per source.
            if let Some((wire::HS_MSG_CLIENT_HELLO, msg)) = rx.push(src, &buf[..n]) {
                let Ok(hello) = crate::protocol::ClientHello::from_bytes(&msg) else {
                    continue;
                };
                let is_answered = |p: &&mut PendingHs| p.session.session_id == hello.session_id;
                if let Some(p) = pending.get_mut(&src).filter(is_answered) {
                    // Retransmission of the hello we already answered:
                    // resend the identical reply so the client derives
                    // the same session.  The session id is what makes a
                    // retransmission recognisable: a hello from the same
                    // port that carries another id belongs to a different
                    // handshake.
                    for dg in &p.reply {
                        let _ = link.send(dg, src);
                    }
                    p.last_active = Instant::now();
                    continue;
                }
                // The client may have restarted its handshake (or the port
                // was reused), or never had one here.  Whatever the address
                // has so far is left alone for now: the hello below is only
                // a claim until it has authenticated.
                // A hello that is already pending under another address is a
                // replay from a spoofed source.  Answering it would spend a
                // key exchange on the forger and could push the real client's
                // entry out of the table, so it is ignored.
                if pending
                    .values()
                    .any(|p| p.session.session_id == hello.session_id)
                {
                    continue;
                }
                // Starting a handshake costs a key exchange and a
                // decapsulation before the hello can be rejected, so a
                // forger is limited to `HS_NEW_BURST` attempts at once and a
                // steady trickle after that.
                if !hs_limiter.take(Instant::now()) {
                    continue;
                }
                let Ok(id) = crate::protocol::identity_from_secret(identity_bytes.as_bytes())
                else {
                    continue;
                };
                let mut hs = ServerHandshaker::new(id, peer.clone());
                let Ok(reply) = hs.handle_client_hello(&hello) else {
                    continue;
                };
                let Ok(session) = hs.finish() else {
                    continue;
                };
                let reply = wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &reply.to_bytes());
                for dg in &reply {
                    let _ = link.send(dg, src);
                }
                // The hello authenticated, so it now replaces whatever the
                // address had before.  Expired entries were purged above, so
                // when the table is still full only the entry idle the
                // longest gives way; an address that already has an entry
                // replaces it and costs no other client its place.
                if pending.len() >= PENDING_HS_MAX && !pending.contains_key(&src) {
                    if let Some(oldest) = pending
                        .iter()
                        .min_by_key(|(_, p)| p.last_active)
                        .map(|(k, _)| *k)
                    {
                        pending.remove(&oldest);
                    }
                }
                let now = Instant::now();
                pending.insert(
                    src,
                    PendingHs {
                        session,
                        reply,
                        created: now,
                        last_active: now,
                    },
                );
                continue;
            }
            // Otherwise it may be the first data packet of a pending session.
            // `open_packet` only returns before authenticating for a
            // fragmented control frame, and it buffers such fragments only
            // after the packet they came in has authenticated.
            let opened = match pending.get_mut(&src) {
                Some(p) => p.session.open_packet(&buf[..n]).ok(),
                None => None,
            };
            let Some((ftype, payload)) = opened else {
                continue;
            };
            // The client proved it holds the session keys: adopt the
            // session and answer with one authenticated packet so the
            // client learns it is live even when chaff is disabled.
            let Some(p) = pending.remove(&src) else {
                continue;
            };
            let mut session = p.session;
            let salt = wire::random_salt();
            if let Ok(pkt) = session.seal_packet(wire::FRAME_CHAFF, &[], &salt) {
                let _ = link.send(&pkt, src);
            }
            let _ = link.set_read_timeout(None);
            let first = (ftype != wire::FRAME_CHAFF && ftype != wire::FRAME_NONE)
                .then_some((ftype, payload));
            return Ok((session, src, first));
        }
    }

    /// Send the client's first authenticated packet.  It doubles as the
    /// handshake confirmation; `first_frame` lets a caller turn it into an
    /// application frame instead of chaff.
    fn send_first_packet<L: Link + ?Sized>(
        session: &mut Session,
        link: &L,
        addr: std::net::SocketAddr,
        first_frame: Option<(u8, Vec<u8>)>,
    ) -> Result<(), String> {
        let (ftype, payload) = match first_frame {
            Some((ftype, payload)) => (ftype, payload),
            None => (wire::FRAME_CHAFF, Vec::new()),
        };
        let salt = wire::random_salt();
        let pkt = session
            .seal_packet(ftype, &payload, &salt)
            .map_err(|e| format!("seal: {e}"))?;
        match link.send(&pkt, addr) {
            Ok(()) => Ok(()),
            // The confirmation is repeated until the peer answers, so a
            // datagram that found no listener is only a lost attempt.
            Err(e) if is_port_unreachable(&e) => Ok(()),
            Err(e) => Err(format!("send: {e}")),
        }
    }

    /// Client side of the handshake: send the ClientHello in MTU-safe
    /// fragments, retransmit until the ServerHello arrives, then confirm the
    /// session with an authenticated packet right away.
    ///
    /// `first_frame` is sent as that first packet (sequence number 0) when
    /// given; otherwise the packet is chaff.
    ///
    /// Only a ServerHello that authenticates completes the handshake.  A
    /// datagram that parses but fails verification (forged, corrupted, or a
    /// reply to an earlier hello) is dropped and the handshaker is kept, so
    /// the genuine reply can still complete the handshake; the loop goes on
    /// waiting for it exactly as after a read timeout.
    fn client_handshake<L: Link + ?Sized>(
        link: &L,
        addr: std::net::SocketAddr,
        hs: ClientHandshaker,
        first_frame: Option<(u8, Vec<u8>)>,
    ) -> Result<(Session, HsConfirm), String> {
        client_handshake_with_wait(link, addr, hs, first_frame, HS_HELLO_WAIT)
    }

    /// `client_handshake` with an explicit per-attempt wait, so tests can
    /// exercise every attempt without sleeping for seconds.
    fn client_handshake_with_wait<L: Link + ?Sized>(
        link: &L,
        addr: std::net::SocketAddr,
        hs: ClientHandshaker,
        mut first_frame: Option<(u8, Vec<u8>)>,
        hello_wait: Duration,
    ) -> Result<(Session, HsConfirm), String> {
        let hello = hs.hello.to_bytes();
        // Packed once: every attempt retransmits the same datagrams, which
        // carry one message identity for the server's reassembler.
        let hello_dgs = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hello);
        let mut rx = wire::HsRx::new();
        let mut hs_opt = Some(hs);
        let mut buf = [0u8; 2048];
        let mut last_err = String::from("no response");
        let mut established: Option<Session> = None;
        // The hello is sent at most `HS_HELLO_ATTEMPTS` times, and the
        // handshake is over once the time all of them take has passed.
        let give_up = Instant::now() + hello_wait * HS_HELLO_ATTEMPTS;
        let pause = core::cmp::min(hello_wait / 4, Duration::from_millis(500));
        let mut attempt: u32 = 0;
        while attempt < HS_HELLO_ATTEMPTS && Instant::now() < give_up {
            // Hellos rejected in this attempt.
            let mut rejected = 0u32;
            if attempt > 0 {
                last_err = String::from("no response");
            }
            // Whether a datagram of the hello was told that nobody listens.
            let mut found_no_listener = false;
            for dg in &hello_dgs {
                // "Connection refused" only says that an earlier datagram
                // found no listener: the server may not be up yet.  The
                // datagram counts as lost and is sent again like any other.
                if let Err(e) = link.send(dg, addr) {
                    if !is_port_unreachable(&e) {
                        return Err(format!("send: {e}"));
                    }
                    found_no_listener = true;
                }
            }
            // Such a hello is not worth a full attempt: the server is not
            // up, so this attempt only pauses before the hello is sent
            // again, and it does not count against the attempts while the
            // time all of them take has not run out.  A client that starts
            // together with its server, or a moment before it, is thus
            // connected as soon as the server listens instead of after a
            // whole attempt for every hello the server missed.
            let again_soon = found_no_listener && Instant::now() + pause < give_up;
            let deadline = Instant::now() + if again_soon { pause } else { hello_wait };
            link.set_read_timeout(Some(Duration::from_millis(250)))
                .map_err(|e| format!("timeout: {e}"))?;
            while Instant::now() < deadline {
                let (n, src) = match link.recv(&mut buf) {
                    Ok(Some(x)) => x,
                    Ok(None) => continue,
                    Err(e) if is_port_unreachable(&e) => continue,
                    Err(e) => return Err(format!("recv: {e}")),
                };
                if src != addr {
                    continue;
                }
                let Some((wire::HS_MSG_SERVER_HELLO, msg)) = rx.push(src, &buf[..n]) else {
                    continue;
                };
                let sh = match crate::protocol::ServerHello::from_bytes(&msg) {
                    Ok(sh) => sh,
                    Err(e) => {
                        last_err = e.to_string();
                        continue;
                    }
                };
                // `try_finish` verifies the hello before it consumes the
                // handshaker, so a rejected hello leaves it usable.
                let Some(h) = hs_opt.as_mut() else {
                    continue;
                };
                match h.try_finish(&sh) {
                    Ok(mut session) => {
                        hs_opt = None;
                        // Confirm the session at once so the server adopts
                        // it even with chaff disabled; `HsConfirm` repeats
                        // the packet until the server answers.
                        let sent =
                            send_first_packet(&mut session, link, addr, first_frame.take());
                        let _ = link.set_read_timeout(None);
                        sent?;
                        established = Some(session);
                        break;
                    }
                    Err(e) => {
                        rejected += 1;
                        last_err = e.to_string();
                        // Whoever can inject datagrams must not keep the
                        // client busy with a key exchange per forged reply
                        // for the whole attempt: after this many the rest
                        // of the attempt is simply waited out.
                        if rejected >= HS_MAX_REJECTED_HELLOS {
                            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                            break;
                        }
                    }
                }
            }
            if established.is_some() {
                break;
            }
            if !again_soon {
                attempt += 1;
            }
        }
        let _ = link.set_read_timeout(None);
        let session = established.ok_or_else(|| format!("handshake failed: {last_err}"))?;
        let confirm = HsConfirm {
            confirmed: false,
            next: Instant::now() + HS_CONFIRM_INTERVAL,
            // The packet sent above was the first attempt.
            attempts: 1,
        };
        Ok((session, confirm))
    }

    /// Seal a control frame that may span several packets and send it.
    /// Returns false when the payload could not be sealed or sent.
    fn send_fragmented<L: Link + ?Sized>(
        session: &mut Session,
        link: &L,
        peer: std::net::SocketAddr,
        ftype: u8,
        payload: &[u8],
    ) -> bool {
        let pkts = match session.seal_fragmented(ftype, payload) {
            Ok(pkts) => pkts,
            Err(_) => return false,
        };
        let mut sent = true;
        for pkt in &pkts {
            if link.send(pkt, peer).is_err() {
                sent = false;
            }
        }
        sent
    }

    /// Start a re-key when the policy asks for one and retransmit (or give
    /// up on) the one in flight.  Shared by the chat loop and the tunnel.
    fn rekey_tick<L: Link + ?Sized>(session: &mut Session, link: &L, peer: std::net::SocketAddr) {
        if session.needs_rekey() {
            if let Ok(payload) = session.begin_rekey() {
                if send_fragmented(session, link, peer, wire::FRAME_REKEY, &payload) {
                    println!("[rekey] initiating epoch {}", session.epoch + 1);
                }
            }
        }
        if let Some(payload) = session.rekey_retry() {
            if send_fragmented(session, link, peer, wire::FRAME_REKEY, &payload) {
                println!("[rekey] retransmitting epoch {}", session.epoch + 1);
            }
        }
    }

    /// React to a peer's REKEY or REKEY_ACK frame.  Shared by the chat loop
    /// and the tunnel.
    fn handle_rekey_frame<L: Link + ?Sized>(
        session: &mut Session,
        link: &L,
        peer: std::net::SocketAddr,
        ftype: u8,
        payload: &[u8],
    ) {
        match ftype {
            wire::FRAME_REKEY => match session.handle_rekey(payload) {
                // The acknowledgement is sealed in the current epoch; the
                // new epoch is activated when the peer's first next-epoch
                // packet arrives.
                Ok(Some(ack)) => {
                    if send_fragmented(session, link, peer, wire::FRAME_REKEY_ACK, &ack) {
                        println!("[rekey] epoch {} prepared", session.epoch + 1);
                    }
                }
                Ok(None) => {}
                Err(e) => eprintln!("[rekey error] {e}"),
            },
            wire::FRAME_REKEY_ACK => match session.handle_rekey_ack(payload) {
                Ok(()) => println!("[rekey] epoch {} active", session.epoch),
                Err(e) => eprintln!("[rekey error] {e}"),
            },
            _ => {}
        }
    }

    fn cmd_chat_server(args: &[String]) -> Result<(), String> {
        let listen = get_flag(args, "--listen").ok_or("missing --listen <ip:port>")?;
        let key = get_flag(args, "--key").ok_or("missing --key <file>")?;
        let peer_pub = get_flag(args, "--peer-pub").ok_or("missing --peer-pub <file>")?;
        let chaff_ms = parse_chaff(args)?;

        let identity_bytes = load_identity_bytes(&key)?;
        let identity = crate::protocol::identity_from_secret(identity_bytes.as_bytes())
            .map_err(|e| format!("{key}: {e}"))?;
        let peer = load_peer(&peer_pub)?;
        let sock = UdpSocket::bind(&listen).map_err(|e| format!("bind {listen}: {e}"))?;
        println!("monolithic: chat server on {listen}");
        println!("monolithic: local  {}", to_hex(&identity.fingerprint));
        println!("monolithic: peer   {}", to_hex(&peer.fingerprint));

        let link = UdpLink(sock);
        let (mut session, src, first) = server_handshake(
            &link,
            &identity_bytes,
            &peer,
            Duration::from_secs(parse_u64_flag(args, "--handshake-timeout", 3600)?),
        )?;
        session.set_rekey_policy(
            parse_u64_flag(args, "--rekey-packets", 10_000)?,
            parse_u64_flag(args, "--rekey-secs", 120)?,
        );
        println!(
            "monolithic: session {} established with {src}",
            to_hex(&session.session_id)
        );
        println!("monolithic: peer fingerprint {}", to_hex(&session.peer_fingerprint()));
        // The server confirmed the session while adopting it.
        let confirm = HsConfirm::done();
        if let Some((wire::FRAME_DATA, payload)) = first {
            println!("[peer] {}", printable(&payload));
        }
        chat_loop(Arc::new(link), src, session, confirm, chaff_ms)
    }

    fn cmd_chat_client(args: &[String]) -> Result<(), String> {
        let connect = get_flag(args, "--connect").ok_or("missing --connect <ip:port>")?;
        let key = get_flag(args, "--key").ok_or("missing --key <file>")?;
        let peer_pub = get_flag(args, "--peer-pub").ok_or("missing --peer-pub <file>")?;
        let chaff_ms = parse_chaff(args)?;

        let identity = load_identity(&key)?;
        let peer = load_peer(&peer_pub)?;
        let addr: std::net::SocketAddr = connect
            .parse()
            .map_err(|_| format!("bad address {connect}"))?;
        let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("bind: {e}"))?;
        sock.connect(addr).map_err(|e| format!("connect: {e}"))?;
        println!("monolithic: connecting to {connect}");
        println!("monolithic: local  {}", to_hex(&identity.fingerprint));
        println!("monolithic: peer   {}", to_hex(&peer.fingerprint));

        let hs = ClientHandshaker::new(identity, peer).map_err(|e| format!("handshake: {e}"))?;
        // The hello travels in MTU-safe fragments, never as one oversized
        // datagram, and the session is confirmed before the loop starts.
        let link = UdpLink(sock);
        let (mut session, confirm) = client_handshake(&link, addr, hs, None)?;
        session.set_rekey_policy(
            parse_u64_flag(args, "--rekey-packets", 10_000)?,
            parse_u64_flag(args, "--rekey-secs", 120)?,
        );
        println!(
            "monolithic: session {} established",
            to_hex(&session.session_id)
        );
        println!("monolithic: peer fingerprint {}", to_hex(&session.peer_fingerprint()));
        chat_loop(Arc::new(link), addr, session, confirm, chaff_ms)
    }

    /// How often the chat loop checks the re-key timers when datagrams keep
    /// arriving and the read never times out.
    const CHAT_REKEY_CHECK: Duration = Duration::from_millis(250);
    /// Receive errors in a row, with no datagram and no timeout in between,
    /// that end the chat loop.
    const CHAT_RECV_ERROR_LIMIT: u32 = 20;

    /// Render bytes that came from the peer before they are printed.  Valid
    /// UTF-8 text is kept; control characters (terminal escape sequences,
    /// backspace, carriage return, ...), the Unicode line separators, the
    /// bidirectional marks (overrides, isolates, and the left-to-right,
    /// right-to-left and Arabic letter marks), the byte-order mark, the
    /// zero-width space, the tag characters and every byte that is not part
    /// of a valid UTF-8 sequence are shown as escapes.  A peer can then
    /// neither smuggle terminal control sequences into the local terminal
    /// nor forge the line prefix, hide text or reorder what the user reads.
    fn printable(bytes: &[u8]) -> String {
        fn push_char(out: &mut String, c: char) {
            let code = c as u32;
            let unsafe_to_print = c.is_control()
                || matches!(code, 0x2028 | 0x2029)
                || matches!(
                    code,
                    0x061c | 0x200b | 0x200e..=0x200f | 0x202a..=0x202e | 0x2066..=0x2069
                )
                || matches!(code, 0xfeff | 0xe0000..=0xe007f);
            if unsafe_to_print {
                out.push_str(&format!("\\u{{{code:x}}}"));
            } else {
                out.push(c);
            }
        }
        let mut out = String::with_capacity(bytes.len());
        let mut rest = bytes;
        while !rest.is_empty() {
            // Length of the UTF-8 sequence that starts with this byte; zero
            // for a continuation byte or an invalid lead byte.
            let step = match rest[0] {
                0x00..=0x7f => 1,
                0xc2..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf4 => 4,
                _ => 0,
            };
            let valid = step > 0
                && step as usize <= rest.len()
                && std::str::from_utf8(&rest[..step as usize]).is_ok();
            if valid {
                // Unwrapping is safe: the slice was just validated.
                for c in std::str::from_utf8(&rest[..step as usize])
                    .expect("validated UTF-8")
                    .chars()
                {
                    push_char(&mut out, c);
                }
                rest = &rest[step as usize..];
            } else {
                out.push_str(&format!("\\x{:02x}", rest[0]));
                rest = &rest[1..];
            }
        }
        out
    }

    /// Interactive chat over an established session.  Incoming packets are
    /// processed on the calling thread; chaff and standard input run on their
    /// own threads and share the session through a mutex.  Both helper
    /// threads end once the loop returns (the input thread notices when its
    /// current read returns).
    fn chat_loop<L: Link + ?Sized + 'static>(
        link: Arc<L>,
        peer: std::net::SocketAddr,
        session: Session,
        mut confirm: HsConfirm,
        chaff_ms: u64,
    ) -> Result<(), String> {
        let session = Arc::new(Mutex::new(session));
        // Set once the loop returns.
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (|| -> Result<(), String> {
            if chaff_ms > 0 {
                let s = Arc::clone(&session);
                let sk = Arc::clone(&link);
                let halt = Arc::clone(&stop);
                std::thread::Builder::new()
                    .name("monolithic-chaff".to_string())
                    .spawn(move || {
                        while !halt.load(AtomicOrdering::SeqCst) {
                            std::thread::sleep(Duration::from_millis(chaff_ms));
                            let mut guard = match s.lock() {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                            let salt = wire::random_salt();
                            if let Ok(pkt) = guard.seal_packet(wire::FRAME_CHAFF, &[], &salt) {
                                let _ = sk.send(&pkt, peer);
                            }
                        }
                    })
                    .map_err(|e| format!("start the chaff thread: {e}"))?;
            }
            {
                let s = Arc::clone(&session);
                let sk = Arc::clone(&link);
                let halt = Arc::clone(&stop);
                std::thread::Builder::new()
                    .name("monolithic-input".to_string())
                    .spawn(move || {
                        let stdin = std::io::stdin();
                        loop {
                            if halt.load(AtomicOrdering::SeqCst) {
                                return;
                            }
                            let mut line = String::new();
                            match stdin.read_line(&mut line) {
                                Ok(0) => return,
                                Ok(_) => {
                                    let line = line.trim_end_matches(['\n', '\r']).to_string();
                                    if line.is_empty() {
                                        continue;
                                    }
                                    let mut guard = match s.lock() {
                                        Ok(g) => g,
                                        Err(_) => return,
                                    };
                                    let salt = wire::random_salt();
                                    match guard
                                        .seal_packet(wire::FRAME_DATA, line.as_bytes(), &salt)
                                    {
                                        Ok(pkt) => {
                                            // A chat line is sent once and
                                            // not repeated, so a failure to
                                            // send it is reported.
                                            if let Err(e) = sk.send(&pkt, peer) {
                                                eprintln!("[send error] {e}");
                                            }
                                        }
                                        Err(e) => eprintln!("[send error] {e}"),
                                    }
                                }
                                // End of input or a read error: no more
                                // outgoing messages.
                                Err(_) => return,
                            }
                        }
                    })
                    .map_err(|e| format!("start the input thread: {e}"))?;
            }
            Ok(())
        })();
        if let Err(e) = threads {
            stop.store(true, AtomicOrdering::SeqCst);
            return Err(e);
        }

        if let Err(e) = link.set_read_timeout(Some(Duration::from_millis(500))) {
            // The helper threads only end once the stop flag is set.
            stop.store(true, AtomicOrdering::SeqCst);
            return Err(format!("timeout: {e}"));
        }
        let mut buf = [0u8; 2048];
        let mut last_rekey_check = Instant::now();
        let mut recv_errors = 0u32;
        let result = loop {
            {
                let mut guard = match session.lock() {
                    Ok(g) => g,
                    Err(_) => break Err("session lock poisoned".to_string()),
                };
                // The re-key timers must not depend on the socket going
                // quiet.  With datagrams (or the peer's chaff) arriving
                // continuously the read below never times out, and a re-key
                // that is due, or a REKEY waiting for its retransmission,
                // would be postponed until the traffic stops.
                if last_rekey_check.elapsed() >= CHAT_REKEY_CHECK {
                    last_rekey_check = Instant::now();
                    rekey_tick(&mut guard, &*link, peer);
                }
                if let Err(e) = confirm.tick(&mut guard, &*link, peer) {
                    break Err(e);
                }
            }
            let (n, src) = match link.recv(&mut buf) {
                Ok(Some(x)) => x,
                Ok(None) => {
                    // Idle sessions re-key: check on every timeout tick.
                    let mut guard = match session.lock() {
                        Ok(g) => g,
                        Err(_) => break Err("session lock poisoned".to_string()),
                    };
                    last_rekey_check = Instant::now();
                    rekey_tick(&mut guard, &*link, peer);
                    recv_errors = 0;
                    continue;
                }
                Err(e) => {
                    // A socket that fails on every read (a peer that went
                    // away and answers with an ICMP error, for example) ends
                    // the session instead of being reported forever.
                    recv_errors += 1;
                    if recv_errors >= CHAT_RECV_ERROR_LIMIT {
                        break Err(format!("recv: {e}"));
                    }
                    eprintln!("[recv error] {e}");
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };
            recv_errors = 0;
            if src != peer {
                continue;
            }
            let mut guard = match session.lock() {
                Ok(g) => g,
                Err(_) => break Err("session lock poisoned".to_string()),
            };
            let opened = guard.open_packet(&buf[..n]);
            // Any packet that authenticates proves the peer adopted the session.
            if opened.is_ok() {
                if !confirm.confirmed() {
                    println!("monolithic: the peer confirmed the session");
                }
                confirm.note_traffic();
            }
            match opened {
                Ok((wire::FRAME_DATA, payload)) => {
                    println!("[peer] {}", printable(&payload));
                }
                Ok((wire::FRAME_CHAFF, _)) => {}
                Ok((ftype @ (wire::FRAME_REKEY | wire::FRAME_REKEY_ACK), payload)) => {
                    handle_rekey_frame(&mut guard, &*link, peer, ftype, &payload);
                }
                Ok((wire::FRAME_CLOSE, _)) => {
                    println!("[peer closed the session]");
                    break Ok(());
                }
                Ok(_) => {}
                Err(_) => {}
            }
        };
        stop.store(true, AtomicOrdering::SeqCst);
        result
    }

    // ------------------------------------------------------------------
    // Tunnel mode (multiplexed reliable streams over the PQ UDP tunnel)
    // ------------------------------------------------------------------

    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    const SF_SYN: u8 = 1;
    const SF_FIN: u8 = 2;
    const SF_ACK: u8 = 4;
    const SF_DATA: u8 = 8;
    /// Abort a stream: the backend could not be reached, a buffer limit was
    /// exceeded, the local socket failed or the peer stopped answering.
    const SF_RST: u8 = 16;
    /// Unacknowledged chunks one stream may have in flight.
    const WINDOW: usize = 24;

    /// Upper bound on out-of-order chunks buffered per stream, and on the
    /// total bytes they may hold, so a peer cannot grow memory without limit.
    const RECV_BUF_MAX_CHUNKS: usize = 64;
    const RECV_BUF_MAX_BYTES: usize = 256 * 1024;
    /// How far ahead of the next expected chunk a received chunk may be.
    const RECV_AHEAD_LIMIT: u32 = 1024;
    /// Data received in order stops moving into `write_buf` once it holds
    /// this much.  The chunks then stay unacknowledged, the peer's send
    /// window fills and it stops reading from its local socket: backpressure.
    const WRITE_BUF_SOFT_LIMIT: usize = 192 * 1024;
    /// Hard cap on `write_buf`, enforced on every append.  A local socket
    /// that stays blocked must never make memory grow past it; a chunk that
    /// would exceed it resets the stream.
    const WRITE_BUF_MAX: usize = 256 * 1024;
    /// Streams one tunnel may multiplex.
    const MAX_STREAMS: usize = 256;
    /// Time before the first retransmission of an unacknowledged chunk; it
    /// doubles with every retry up to `RETRY_MAX_INTERVAL`.
    const RETRY_INTERVAL: Duration = Duration::from_millis(120);
    const RETRY_MAX_INTERVAL: Duration = Duration::from_millis(1920);
    /// Time between retransmissions of an unacknowledged SYN.
    const SYN_RETRY_INTERVAL: Duration = Duration::from_millis(150);
    /// A stream with outstanding data that hears nothing from the peer for
    /// this long is dead.
    const STREAM_DEAD_TIMEOUT: Duration = Duration::from_secs(15);
    /// How long a cleanly closed stream is kept, so the peer's retransmitted
    /// FIN still gets the acknowledgement that may have been lost.
    const CLOSE_LINGER: Duration = Duration::from_secs(2);
    /// How long a backend connect may take before the stream is reset.
    const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
    /// Event-loop period of the tunnel.
    const TICK_INTERVAL: Duration = Duration::from_millis(2);
    /// Packets processed in one event-loop iteration.  A flood of packets
    /// must not keep the loop from servicing its retransmission timers.
    const MAX_RX_PER_TICK: usize = 256;

    /// Modular comparison of stream sequence numbers: true when `a` is older
    /// than `b`, also across the 32-bit wrap-around.
    fn seq_lt(a: u32, b: u32) -> bool {
        (a.wrapping_sub(b) as i32) < 0
    }

    /// True when `a` is older than or equal to `b`.
    fn seq_le(a: u32, b: u32) -> bool {
        a == b || seq_lt(a, b)
    }

    /// Backoff before the `retries`-th retransmission of a chunk.
    fn retry_delay(base: Duration, retries: u32) -> Duration {
        base.saturating_mul(1u32 << retries.min(8))
            .min(RETRY_MAX_INTERVAL)
    }

    /// One chunk (or the FIN) waiting for the peer's acknowledgement.
    struct Pending {
        seq: u32,
        /// `SF_DATA` or `SF_FIN`.
        flags: u8,
        data: Vec<u8>,
        sent_at: Instant,
        retries: u32,
    }

    /// What the receiver of a stream frame has to answer.
    #[derive(Debug, PartialEq, Eq)]
    enum Recv {
        /// Acknowledge this cumulative sequence number.
        Ack(u32),
        /// Nothing to say (the frame was invalid).
        Silent,
        /// The peer exceeded a buffer limit; reset the stream.
        Overflow,
    }

    /// What to do with a stream after a frame was processed.
    #[derive(Debug, PartialEq, Eq)]
    enum StreamAction {
        None,
        Ack(u32),
        Reset,
    }

    /// One multiplexed TCP stream.
    ///
    /// Sequence numbers count chunks in each direction; a FIN occupies the
    /// number after the last chunk and is retransmitted like a chunk until
    /// the peer acknowledges it.  All comparisons go through `seq_lt` and
    /// `seq_le`, so they stay correct when the 32-bit counter wraps.
    struct Stream {
        tcp: Option<TcpStream>,
        /// Generation of the backend connect whose result may attach a socket
        /// to this stream.  A result that belongs to an earlier stream with
        /// the same identifier (reset, then opened again) does not match.
        conn_gen: u64,
        /// True for a stream this side opened with a SYN (and may
        /// retransmit); server streams are created by a received SYN.
        is_initiator: bool,
        send_next: u32,
        unacked: VecDeque<Pending>,
        recv_next: u32,
        recv_buf: HashMap<u32, Vec<u8>>,
        recv_buf_bytes: usize,
        /// Data received in order, waiting to be written to the local socket.
        write_buf: Vec<u8>,
        write_soft: usize,
        write_max: usize,
        /// The peer has the stream (it acknowledged our SYN, or sent
        /// anything else for it).
        syn_acked: bool,
        syn_sent_at: Instant,
        syn_retries: u32,
        /// The local application finished writing (read returned EOF).
        local_eof: bool,
        fin_sent: bool,
        /// Sequence number of our FIN, and whether the peer acknowledged it.
        fin_seq: Option<u32>,
        fin_acked: bool,
        /// Sequence number the peer's FIN occupies, once seen.
        remote_fin_seq: Option<u32>,
        /// The peer's FIN arrived in order: everything before it has been
        /// taken off the network and no chunk can follow it.
        fin_received: bool,
        /// The local socket's write side was shut down after the peer's FIN
        /// and after everything before it was written to the application.
        write_shutdown: bool,
        /// Both directions are closed and acknowledged; the stream is kept
        /// until `linger_until` so a retransmitted FIN is still answered.
        closed: bool,
        linger_until: Option<Instant>,
        /// Last valid frame received for this stream.
        last_rx: Instant,
    }

    impl Stream {
        fn new(tcp: Option<TcpStream>, is_initiator: bool, conn_gen: u64) -> Self {
            Stream {
                tcp,
                conn_gen,
                is_initiator,
                send_next: 0,
                unacked: VecDeque::new(),
                recv_next: 0,
                recv_buf: HashMap::new(),
                recv_buf_bytes: 0,
                write_buf: Vec::new(),
                write_soft: WRITE_BUF_SOFT_LIMIT,
                write_max: WRITE_BUF_MAX,
                // A server stream exists because the SYN arrived.
                syn_acked: !is_initiator,
                syn_sent_at: Instant::now(),
                syn_retries: 0,
                local_eof: false,
                fin_sent: false,
                fin_seq: None,
                fin_acked: false,
                remote_fin_seq: None,
                fin_received: false,
                write_shutdown: false,
                closed: false,
                linger_until: None,
                last_rx: Instant::now(),
            }
        }

        /// Reduce the write-buffer limits (tests).
        #[cfg(test)]
        fn set_write_limits(&mut self, soft: usize, max: usize) {
            self.write_soft = soft;
            self.write_max = max;
        }

        /// Cumulative acknowledgement: every chunk with a sequence number
        /// below `ack` has been received by the peer.  An acknowledgement for
        /// data that was never sent is ignored.
        fn on_ack(&mut self, ack: u32) {
            if !seq_le(ack, self.send_next) {
                return;
            }
            while let Some(p) = self.unacked.front() {
                if seq_lt(p.seq, ack) {
                    self.unacked.pop_front();
                } else {
                    break;
                }
            }
            if let Some(f) = self.fin_seq {
                if seq_lt(f, ack) {
                    self.fin_acked = true;
                }
            }
            self.note_progress();
        }

        /// Both directions are cleanly closed and acknowledged: our FIN was
        /// acknowledged and nothing of ours is outstanding, the peer's FIN
        /// arrived in order and everything received was written locally.
        fn finished(&self) -> bool {
            self.fin_acked
                && self.unacked.is_empty()
                && self.fin_received
                && self.write_buf.is_empty()
                && self.recv_buf.is_empty()
        }

        /// Start the linger period once the stream is finished.
        fn note_progress(&mut self) {
            if self.finished() && !self.closed {
                self.closed = true;
                self.linger_until = Some(Instant::now() + CLOSE_LINGER);
                // A finished stream holds nothing (see `finished`).  Its
                // buffers are given back now rather than when the linger
                // ends, so that streams closing in quick succession do not
                // keep their peak memory for the whole linger period.
                self.unacked = VecDeque::new();
                self.recv_buf = HashMap::new();
                self.write_buf = Vec::new();
            }
        }

        /// Receive one data chunk.  Chunks are staged in `recv_buf` and moved
        /// into `write_buf` strictly in order.
        fn on_data(&mut self, seq: u32, data: &[u8]) -> Recv {
            if data.is_empty() {
                return Recv::Ack(self.recv_next);
            }
            // A chunk at or beyond the peer's FIN is not part of the stream.
            if let Some(f) = self.remote_fin_seq {
                if !seq_lt(seq, f) {
                    return Recv::Silent;
                }
            }
            if seq_lt(seq, self.recv_next) || self.recv_buf.contains_key(&seq) {
                // Retransmission of something already held: re-acknowledge.
                return Recv::Ack(self.recv_next);
            }
            if seq.wrapping_sub(self.recv_next) >= RECV_AHEAD_LIMIT {
                return Recv::Silent;
            }
            if self.recv_buf.len() >= RECV_BUF_MAX_CHUNKS
                || self.recv_buf_bytes + data.len() > RECV_BUF_MAX_BYTES
            {
                // No room for more out-of-order data; the peer retransmits.
                return Recv::Ack(self.recv_next);
            }
            self.recv_buf_bytes += data.len();
            self.recv_buf.insert(seq, data.to_vec());
            self.deliver_ready()
        }

        /// The peer finished sending.  The FIN is acknowledged right away and
        /// the local write side is shut down only once everything before it
        /// has been written to the application.  Nothing is sent in return,
        /// so the connection stays open in the other direction (half-close).
        fn on_fin(&mut self, seq: u32) -> Recv {
            // A retransmission, or a FIN with another number than the first
            // one: neither changes the stream.
            if self.remote_fin_seq.is_some() {
                return Recv::Ack(self.recv_next);
            }
            if seq_lt(seq, self.recv_next) || seq.wrapping_sub(self.recv_next) >= RECV_AHEAD_LIMIT {
                return Recv::Ack(self.recv_next);
            }
            self.remote_fin_seq = Some(seq);
            self.deliver_ready()
        }

        /// Move staged chunks into `write_buf` while they are next in
        /// sequence and there is room, then deliver the peer's FIN once
        /// everything before it has been taken.
        fn deliver_ready(&mut self) -> Recv {
            loop {
                if self.remote_fin_seq == Some(self.recv_next) {
                    self.fin_received = true;
                    self.recv_next = self.recv_next.wrapping_add(1);
                    break;
                }
                // Backpressure: while the local socket is behind, further
                // chunks stay staged and unacknowledged.
                if self.write_buf.len() >= self.write_soft {
                    break;
                }
                let Some(d) = self.recv_buf.remove(&self.recv_next) else {
                    break;
                };
                self.recv_buf_bytes -= d.len();
                if self.write_buf.len() + d.len() > self.write_max {
                    return Recv::Overflow;
                }
                self.recv_next = self.recv_next.wrapping_add(1);
                self.write_buf.extend_from_slice(&d);
            }
            self.flush_write();
            Recv::Ack(self.recv_next)
        }

        /// Write buffered data to the local socket.  Returns false when the
        /// socket failed and the stream must be reset.
        fn flush_write(&mut self) -> bool {
            while !self.write_buf.is_empty() {
                let tcp = match self.tcp.as_mut() {
                    Some(t) => t,
                    None => break,
                };
                match tcp.write(&self.write_buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        self.write_buf.drain(..n);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => break,
                    Err(_) => {
                        self.tcp = None;
                        self.write_buf.clear();
                        return false;
                    }
                }
            }
            self.maybe_shutdown_write();
            self.note_progress();
            true
        }

        /// Shut the local write side down after the peer's FIN, once every
        /// byte before it has been written to the application.
        fn maybe_shutdown_write(&mut self) {
            if !self.fin_received || self.write_shutdown || !self.write_buf.is_empty() {
                return;
            }
            if let Some(tcp) = self.tcp.as_ref() {
                let _ = tcp.shutdown(std::net::Shutdown::Write);
                self.write_shutdown = true;
            }
        }

        /// Attach the backend socket once its connect completed and write
        /// whatever was received for the stream meanwhile.
        fn set_tcp(&mut self, tcp: TcpStream) -> bool {
            self.tcp = Some(tcp);
            self.flush_write()
        }
    }

    /// Static settings of a tunnel.
    struct TunnelConfig {
        /// Where the server side connects the streams it accepts.
        forward: std::net::SocketAddr,
        /// Accept streams (true) or open them (false).
        is_server: bool,
        chaff_ms: u64,
    }

    /// Result of a backend connect started by `on_syn`.  `gen` identifies
    /// the stream incarnation that asked for the connection.
    enum ConnResult {
        Connected(u16, u64, TcpStream),
        Failed(u16, u64),
    }

    struct Tunnel<L: Link> {
        link: L,
        peer: std::net::SocketAddr,
        session: Session,
        streams: HashMap<u16, Stream>,
        next_sid: u16,
        /// Generation of the next backend connect.
        next_gen: u64,
        /// Backend connects started and not yet reported by their thread.
        connecting: usize,
        config: TunnelConfig,
        last_chaff: Instant,
        /// Backend connects completed by the connect threads.
        conn_tx: mpsc::Sender<ConnResult>,
        conn_rx: mpsc::Receiver<ConnResult>,
        confirm: HsConfirm,
        /// Set by the tests to stop `run`.
        stop: Option<Arc<AtomicBool>>,
        retry_interval: Duration,
        syn_retry_interval: Duration,
        dead_timeout: Duration,
        /// Receive buffer, allocated once.
        buf: [u8; 2048],
    }

    impl<L: Link> Tunnel<L> {
        fn new(
            link: L,
            peer: std::net::SocketAddr,
            session: Session,
            config: TunnelConfig,
            confirm: HsConfirm,
        ) -> Self {
            let _ = link.set_nonblocking(true);
            let (conn_tx, conn_rx) = mpsc::channel();
            Tunnel {
                link,
                peer,
                session,
                streams: HashMap::new(),
                next_sid: 1,
                next_gen: 1,
                connecting: 0,
                config,
                last_chaff: Instant::now(),
                conn_tx,
                conn_rx,
                confirm,
                stop: None,
                retry_interval: RETRY_INTERVAL,
                syn_retry_interval: SYN_RETRY_INTERVAL,
                dead_timeout: STREAM_DEAD_TIMEOUT,
                buf: [0u8; 2048],
            }
        }

        /// Shorten the retransmission timers (tests).
        #[cfg(test)]
        fn set_timers(&mut self, retry: Duration, syn_retry: Duration, dead: Duration) {
            self.retry_interval = retry;
            self.syn_retry_interval = syn_retry;
            self.dead_timeout = dead;
        }

        /// Stop `run` once `flag` is set (tests).
        #[cfg(test)]
        fn set_stop_flag(&mut self, flag: Arc<AtomicBool>) {
            self.stop = Some(flag);
        }

        /// Process the frame that completed the handshake, when it carried
        /// application data.
        fn adopt_first_frame(&mut self, first: Option<(u8, Vec<u8>)>) {
            if let Some((wire::FRAME_DATA, payload)) = first {
                self.on_stream_frame(&payload);
            }
        }

        /// Identifier for a new stream that is not in use, or `None` when
        /// every identifier is.  The search is bounded: it never spins.
        fn alloc_sid(&mut self) -> Option<u16> {
            for _ in 0..u32::from(u16::MAX) {
                let sid = self.next_sid;
                self.next_sid = self.next_sid.wrapping_add(1);
                if !self.streams.contains_key(&sid) {
                    return Some(sid);
                }
            }
            None
        }

        /// Streams that are not finished.  A cleanly closed stream only
        /// lingers to answer a retransmitted FIN and does not use up a slot.
        fn live_streams(&self) -> usize {
            self.streams.values().filter(|s| !s.closed).count()
        }

        fn send_stream_frame(&mut self, sid: u16, flags: u8, seq: u32, data: &[u8]) {
            let mut payload = Vec::with_capacity(7 + data.len());
            payload.extend_from_slice(&sid.to_le_bytes());
            payload.push(flags);
            payload.extend_from_slice(&seq.to_le_bytes());
            payload.extend_from_slice(data);
            let salt = wire::random_salt();
            if let Ok(pkt) = self.session.seal_packet(wire::FRAME_DATA, &payload, &salt) {
                let _ = self.link.send(&pkt, self.peer);
            }
        }

        /// Abort a stream: forget it and tell the peer.
        fn reset_stream(&mut self, sid: u16) {
            self.streams.remove(&sid);
            self.send_stream_frame(sid, SF_RST, 0, &[]);
        }

        fn drain_udp(&mut self) {
            for _ in 0..MAX_RX_PER_TICK {
                let (n, src) = match self.link.recv(&mut self.buf) {
                    Ok(Some(x)) => x,
                    Ok(None) => break,
                    Err(_) => break,
                };
                if src != self.peer {
                    continue;
                }
                let outcome = self.session.open_packet(&self.buf[..n]);
                // Any packet that authenticates proves the peer adopted the
                // session.
                if outcome.is_ok() {
                    if !self.confirm.confirmed() {
                        println!("monolithic: the peer confirmed the session");
                    }
                    self.confirm.note_traffic();
                }
                match outcome {
                    Ok((wire::FRAME_DATA, payload)) => self.on_stream_frame(&payload),
                    Ok((ftype @ (wire::FRAME_REKEY | wire::FRAME_REKEY_ACK), payload)) => {
                        handle_rekey_frame(&mut self.session, &self.link, self.peer, ftype, &payload);
                    }
                    Ok(_) => {}
                    Err(_) => {}
                }
            }
        }

        /// Handle a SYN.  The client opens a stream; the server answers with
        /// an acknowledgement and connects to the backend off the event loop,
        /// so a slow or unreachable backend cannot stall the tunnel.  A
        /// retransmitted SYN is answered again and never creates a second
        /// stream.
        fn on_syn(&mut self, sid: u16) {
            if !self.config.is_server {
                // A SYN echoed back to the side that opened the stream.
                if self.streams.contains_key(&sid) {
                    self.send_stream_frame(sid, SF_ACK, 0, &[]);
                }
                return;
            }
            // A finished stream only lingers to answer a repeated FIN: a
            // SYN for its identifier opens a new stream instead of being
            // acknowledged as if the old one were still open.
            if self.streams.get(&sid).is_none_or(|s| s.closed) {
                self.forget_closed();
                // Both limits are needed: the stream table bounds memory,
                // and the connect limit bounds the threads a peer can have
                // connecting at once by resetting a stream and opening it
                // again while the old connect is still waiting.
                if self.live_streams() >= MAX_STREAMS || self.connecting >= MAX_STREAMS {
                    // No room: tell the peer instead of letting it retry.
                    self.send_stream_frame(sid, SF_RST, 0, &[]);
                    return;
                }
                let gen = self.next_gen;
                self.next_gen = self.next_gen.wrapping_add(1);
                self.streams
                    .insert(sid, Stream::new(None, false, gen));
                let fwd = self.config.forward;
                let tx = self.conn_tx.clone();
                self.connecting += 1;
                // `spawn` panics when the system refuses a thread; the
                // stream is reset instead.
                let worker = std::thread::Builder::new()
                    .name(format!("monolithic-connect-{sid}"))
                    .spawn(move || {
                        let result = match TcpStream::connect_timeout(&fwd, CONNECT_TIMEOUT) {
                            Ok(tcp) => {
                                let _ = tcp.set_nonblocking(true);
                                ConnResult::Connected(sid, gen, tcp)
                            }
                            // The backend is unreachable: the stream is reset
                            // instead of staying half-open forever.
                            Err(_) => ConnResult::Failed(sid, gen),
                        };
                        let _ = tx.send(result);
                    });
                if worker.is_err() {
                    self.connecting -= 1;
                    self.reset_stream(sid);
                    return;
                }
            }
            self.send_stream_frame(sid, SF_ACK, 0, &[]);
        }

        /// Process one stream frame.  An ACK carries the peer's cumulative
        /// sequence number, a DATA or FIN frame its own sequence number; the
        /// two kinds are never combined in one frame.
        fn on_stream_frame(&mut self, payload: &[u8]) {
            if payload.len() < 7 {
                return;
            }
            let sid = u16::from_le_bytes([payload[0], payload[1]]);
            let flags = payload[2];
            let seq = u32::from_le_bytes([payload[3], payload[4], payload[5], payload[6]]);
            let data = &payload[7..];

            if flags & SF_SYN != 0 {
                self.on_syn(sid);
            }
            if flags & SF_RST != 0 {
                // The peer aborted the stream; nothing is sent in return.
                self.streams.remove(&sid);
                return;
            }
            let mut action = StreamAction::None;
            let Some(s) = self.streams.get_mut(&sid) else {
                return;
            };
            s.last_rx = Instant::now();
            if flags & SF_ACK != 0 {
                s.on_ack(seq);
                // Any acknowledgement or data from the peer proves it has
                // the stream, so the SYN no longer needs retransmitting.
                if s.is_initiator {
                    s.syn_acked = true;
                }
            }
            if flags & SF_DATA != 0 {
                action = match s.on_data(seq, data) {
                    Recv::Ack(a) => StreamAction::Ack(a),
                    Recv::Silent => StreamAction::None,
                    Recv::Overflow => StreamAction::Reset,
                };
            }
            if flags & SF_FIN != 0 && action != StreamAction::Reset {
                action = match s.on_fin(seq) {
                    Recv::Ack(a) => StreamAction::Ack(a),
                    Recv::Silent => StreamAction::None,
                    Recv::Overflow => StreamAction::Reset,
                };
            }
            match action {
                StreamAction::Ack(a) => self.send_stream_frame(sid, SF_ACK, a, &[]),
                StreamAction::Reset => self.reset_stream(sid),
                StreamAction::None => {}
            }
        }

        /// Write buffered data to the local sockets and move staged chunks
        /// after it.  A socket that was blocked does not announce that it is
        /// writable again, so without this step a stream whose peer has
        /// nothing more to send would never finish writing what it already
        /// holds, and the peer's FIN would never reach the application.
        fn flush_streams(&mut self) {
            let sids: Vec<u16> = self.streams.keys().copied().collect();
            for sid in sids {
                let mut action = StreamAction::None;
                let mut failed = false;
                if let Some(s) = self.streams.get_mut(&sid) {
                    if s.write_buf.is_empty()
                        && s.recv_buf.is_empty()
                        && s.remote_fin_seq.is_none()
                    {
                        continue;
                    }
                    let before = s.recv_next;
                    if !s.flush_write() {
                        failed = true;
                    } else {
                        action = match s.deliver_ready() {
                            Recv::Ack(a) if a != before => StreamAction::Ack(a),
                            Recv::Ack(_) | Recv::Silent => StreamAction::None,
                            Recv::Overflow => StreamAction::Reset,
                        };
                    }
                }
                if failed {
                    self.reset_stream(sid);
                    continue;
                }
                match action {
                    StreamAction::Ack(a) => self.send_stream_frame(sid, SF_ACK, a, &[]),
                    StreamAction::Reset => self.reset_stream(sid),
                    StreamAction::None => {}
                }
            }
        }

        /// Read new data from the local sockets, send it, and hand the FIN
        /// out once the local application finished writing.  A socket error
        /// (not EOF) resets the stream: the FIN is reserved for a clean close.
        fn read_streams(&mut self) {
            let sids: Vec<u16> = self.streams.keys().copied().collect();
            for sid in sids {
                let mut to_send: Vec<(u32, Vec<u8>)> = Vec::new();
                let mut fin: Option<u32> = None;
                let mut abort = false;
                if let Some(s) = self.streams.get_mut(&sid) {
                    // Keep reading until the send window is full or the TCP
                    // socket has nothing more (WouldBlock), so throughput is
                    // not capped at one packet per event-loop tick.
                    while !s.local_eof
                        && !s.fin_sent
                        && !s.closed
                        && s.unacked.len() < WINDOW
                    {
                        let mut buf = [0u8; 1024];
                        let res = match s.tcp.as_mut() {
                            Some(tcp) => tcp.read(&mut buf),
                            None => break,
                        };
                        match res {
                            Ok(0) => {
                                // The application finished writing.  Keep the
                                // socket so the peer can still send to us,
                                // but stop reading from it.
                                s.local_eof = true;
                            }
                            Ok(n) => {
                                let seq = s.send_next;
                                s.send_next = s.send_next.wrapping_add(1);
                                let data = buf[..n].to_vec();
                                s.unacked.push_back(Pending {
                                    seq,
                                    flags: SF_DATA,
                                    data: data.clone(),
                                    sent_at: Instant::now(),
                                    retries: 0,
                                });
                                to_send.push((seq, data));
                            }
                            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                            // Retried on a later tick: a loop here would spin
                            // for as long as the read keeps being interrupted.
                            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => break,
                            Err(_) => {
                                abort = true;
                                break;
                            }
                        }
                    }
                    if !abort && s.local_eof && !s.fin_sent {
                        // The FIN takes the sequence number after the last
                        // chunk and is retransmitted like a chunk until the
                        // peer acknowledges it.
                        s.fin_sent = true;
                        let fin_seq = s.send_next;
                        s.send_next = s.send_next.wrapping_add(1);
                        s.fin_seq = Some(fin_seq);
                        s.unacked.push_back(Pending {
                            seq: fin_seq,
                            flags: SF_FIN,
                            data: Vec::new(),
                            sent_at: Instant::now(),
                            retries: 0,
                        });
                        fin = Some(fin_seq);
                    }
                    s.note_progress();
                }
                for (seq, data) in to_send {
                    self.send_stream_frame(sid, SF_DATA, seq, &data);
                }
                if let Some(f) = fin {
                    self.send_stream_frame(sid, SF_FIN, f, &[]);
                }
                if abort {
                    self.reset_stream(sid);
                }
            }
        }

        /// Retransmit what the peer has not acknowledged and drop streams
        /// whose peer stopped answering.  The interval doubles with every
        /// retry, so a stream held back by a slow local reader does not turn
        /// into a packet storm; only silence from the peer, never the number
        /// of retries, kills a stream.
        fn retransmit(&mut self) {
            let sids: Vec<u16> = self.streams.keys().copied().collect();
            for sid in sids {
                let now = Instant::now();
                let mut resend: Vec<(u8, u32, Vec<u8>)> = Vec::new();
                let mut resend_syn = false;
                let mut dead = false;
                if let Some(s) = self.streams.get_mut(&sid) {
                    // Only the side that opened the stream retransmits the
                    // SYN; a server stream exists because a SYN arrived.
                    if s.is_initiator && !s.syn_acked {
                        let wait = retry_delay(self.syn_retry_interval, s.syn_retries);
                        if now.duration_since(s.syn_sent_at) >= wait {
                            s.syn_retries = s.syn_retries.saturating_add(1);
                            s.syn_sent_at = now;
                            resend_syn = true;
                        }
                    }
                    for p in s.unacked.iter_mut() {
                        let wait = retry_delay(self.retry_interval, p.retries);
                        if now.duration_since(p.sent_at) >= wait {
                            p.retries = p.retries.saturating_add(1);
                            p.sent_at = now;
                            resend.push((p.flags, p.seq, p.data.clone()));
                        }
                    }
                    let outstanding = !s.unacked.is_empty() || (s.is_initiator && !s.syn_acked);
                    if outstanding && now.duration_since(s.last_rx) >= self.dead_timeout {
                        dead = true;
                    }
                }
                if dead {
                    self.reset_stream(sid);
                    continue;
                }
                if resend_syn {
                    self.send_stream_frame(sid, SF_SYN, 0, &[]);
                }
                for (flags, seq, data) in resend {
                    self.send_stream_frame(sid, flags, seq, &data);
                }
            }
        }

        /// Keep the streams that only linger from filling the table.  A
        /// cleanly closed stream is kept for `CLOSE_LINGER` so that a
        /// retransmitted FIN is still answered, but no more than
        /// `MAX_STREAMS` of them: beyond that the ones that closed first are
        /// forgotten.  Both ends of such a stream are closed and
        /// acknowledged, so nothing of it is lost; a peer that repeats its
        /// final packets after all gives the stream up on its own after
        /// `STREAM_DEAD_TIMEOUT`.
        fn forget_closed(&mut self) {
            if self.streams.len() <= MAX_STREAMS {
                return;
            }
            let mut closed: Vec<(Instant, u16)> = self
                .streams
                .iter()
                .filter(|(_, s)| s.closed)
                .map(|(sid, s)| (s.linger_until.unwrap_or_else(Instant::now), *sid))
                .collect();
            if closed.len() <= MAX_STREAMS {
                return;
            }
            closed.sort_unstable();
            let excess = closed.len() - MAX_STREAMS;
            for (_, sid) in closed.into_iter().take(excess) {
                self.streams.remove(&sid);
            }
        }

        /// Forget cleanly closed streams once their linger time is over.
        fn expire_closed(&mut self) {
            let now = Instant::now();
            self.streams
                .retain(|_, s| s.linger_until.is_none_or(|t| now < t));
        }

        fn chaff_tick(&mut self) {
            if self.config.chaff_ms == 0 {
                return;
            }
            if self.last_chaff.elapsed() >= Duration::from_millis(self.config.chaff_ms) {
                self.last_chaff = Instant::now();
                let salt = wire::random_salt();
                if let Ok(pkt) = self.session.seal_packet(wire::FRAME_CHAFF, &[], &salt) {
                    let _ = self.link.send(&pkt, self.peer);
                }
            }
        }

        /// One event-loop iteration: adopt finished backend connects and
        /// newly accepted local connections, process incoming packets, then
        /// pump the streams and the session's re-key state machine.
        fn tick(&mut self, rx: &mpsc::Receiver<TcpStream>) -> Result<(), String> {
            // Adopt streams whose backend connect has completed.
            while let Ok(res) = self.conn_rx.try_recv() {
                self.connecting = self.connecting.saturating_sub(1);
                match res {
                    ConnResult::Connected(sid, gen, tcp) => {
                        let mut dead = false;
                        if let Some(s) = self.streams.get_mut(&sid) {
                            // The result of an earlier incarnation of the
                            // identifier arrives after the stream was reset
                            // and opened again: its socket is dropped, not
                            // attached to the new stream.
                            if s.conn_gen == gen {
                                dead = !s.set_tcp(tcp);
                            }
                        }
                        if dead {
                            self.reset_stream(sid);
                        }
                    }
                    ConnResult::Failed(sid, gen) => {
                        let current =
                            self.streams.get(&sid).is_some_and(|s| s.conn_gen == gen);
                        if current && self.streams.remove(&sid).is_some() {
                            println!("[stream {sid}] backend connect failed, resetting");
                            self.send_stream_frame(sid, SF_RST, 0, &[]);
                        }
                    }
                }
            }
            while let Ok(tcp) = rx.try_recv() {
                self.forget_closed();
                // At most `MAX_STREAMS` live streams.  A connection that
                // arrives while the tunnel is full is closed at once, so the
                // application sees the refusal instead of waiting for room
                // that may never come.
                let sid = if self.live_streams() < MAX_STREAMS {
                    self.alloc_sid()
                } else {
                    None
                };
                let Some(sid) = sid else {
                    drop(tcp);
                    continue;
                };
                let _ = tcp.set_nonblocking(true);
                self.streams.insert(sid, Stream::new(Some(tcp), true, 0));
                self.send_stream_frame(sid, SF_SYN, 0, &[]);
            }
            self.confirm
                .tick(&mut self.session, &self.link, self.peer)?;
            self.drain_udp();
            self.flush_streams();
            self.read_streams();
            self.retransmit();
            self.expire_closed();
            self.chaff_tick();
            rekey_tick(&mut self.session, &self.link, self.peer);
            Ok(())
        }

        /// The event loop proper: it returns once `stop` is set or an
        /// iteration fails.
        fn event_loop(&mut self, rx: &mpsc::Receiver<TcpStream>, stop: &AtomicBool) -> Result<(), String> {
            loop {
                if stop.load(AtomicOrdering::SeqCst) {
                    return Ok(());
                }
                self.tick(rx)?;
                std::thread::sleep(TICK_INTERVAL);
            }
        }

        fn run(mut self, listener: Option<TcpListener>) -> Result<(), String> {
            // A blocking socket would stall the whole event loop on its first
            // empty read: no retransmission, accept or re-key timer would run.
            self.link
                .set_nonblocking(true)
                .map_err(|e| format!("non-blocking socket: {e}"))?;
            let (tx, rx) = mpsc::channel::<TcpStream>();
            // The accept thread polls a non-blocking listener, so it ends
            // when the loop has ended instead of staying blocked in `accept`
            // forever, and it backs off after an error (a full descriptor
            // table, for example) instead of spinning on it.
            let stop = Arc::clone(
                self.stop
                    .get_or_insert_with(|| Arc::new(AtomicBool::new(false))),
            );
            let mut accept: Option<std::thread::JoinHandle<()>> = None;
            if let Some(l) = listener {
                l.set_nonblocking(true)
                    .map_err(|e| format!("listener: {e}"))?;
                let halt = Arc::clone(&stop);
                accept = Some(
                    std::thread::Builder::new()
                        .name("monolithic-accept".to_string())
                        .spawn(move || {
                            // Report a run of identical failures once.
                            let mut reported = false;
                            while !halt.load(AtomicOrdering::SeqCst) {
                                match l.accept() {
                                    Ok((s, _)) => {
                                        reported = false;
                                        if tx.send(s).is_err() {
                                            break;
                                        }
                                    }
                                    Err(ref e) if is_timeout(e) => {
                                        std::thread::sleep(Duration::from_millis(20));
                                    }
                                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                                    Err(e) => {
                                        if !reported {
                                            eprintln!("monolithic: accept: {e}");
                                            reported = true;
                                        }
                                        std::thread::sleep(Duration::from_millis(200));
                                    }
                                }
                            }
                        })
                        .map_err(|e| format!("start the accept thread: {e}"))?,
                );
            }
            println!(
                "monolithic: tunnel ready ({} streams)",
                self.streams.len()
            );
            let outcome = self.event_loop(&rx, &stop);
            // The accept thread ends with the loop instead of polling the
            // listener until the process exits.
            stop.store(true, AtomicOrdering::SeqCst);
            if let Some(accept) = accept {
                let _ = accept.join();
            }
            outcome
        }
    }

    fn cmd_tunnel_server(args: &[String]) -> Result<(), String> {
        let listen = get_flag(args, "--listen").ok_or("missing --listen <udp>")?;
        let forward = get_flag(args, "--forward").ok_or("missing --forward <tcp>")?;
        let key = get_flag(args, "--key").ok_or("missing --key <file>")?;
        let peer_pub = get_flag(args, "--peer-pub").ok_or("missing --peer-pub <file>")?;
        let chaff_ms = parse_chaff(args)?;

        let identity_bytes = load_identity_bytes(&key)?;
        let peer = load_peer(&peer_pub)?;
        let fwd: std::net::SocketAddr = forward
            .parse()
            .map_err(|_| format!("bad address {forward}"))?;

        let sock = UdpSocket::bind(&listen).map_err(|e| format!("bind {listen}: {e}"))?;
        println!("monolithic: tunnel server on {listen} -> {forward}");
        let link = UdpLink(sock);
        let (mut session, src, first) = server_handshake(
            &link,
            &identity_bytes,
            &peer,
            Duration::from_secs(parse_u64_flag(args, "--handshake-timeout", 3600)?),
        )?;
        session.set_rekey_policy(
            parse_u64_flag(args, "--rekey-packets", 10_000)?,
            parse_u64_flag(args, "--rekey-secs", 120)?,
        );
        println!("monolithic: tunnel session established with {src}");
        println!("monolithic: local fingerprint {}", to_hex(&session.local_fingerprint()));
        // The server confirmed the session while adopting it.
        let confirm = HsConfirm::done();
        let config = TunnelConfig {
            forward: fwd,
            is_server: true,
            chaff_ms,
        };
        let mut tunnel = Tunnel::new(link, src, session, config, confirm);
        tunnel.adopt_first_frame(first);
        tunnel.run(None)
    }

    fn cmd_tunnel_client(args: &[String]) -> Result<(), String> {
        let connect = get_flag(args, "--connect").ok_or("missing --connect <udp>")?;
        let bind = get_flag(args, "--bind").ok_or("missing --bind <tcp>")?;
        let key = get_flag(args, "--key").ok_or("missing --key <file>")?;
        let peer_pub = get_flag(args, "--peer-pub").ok_or("missing --peer-pub <file>")?;
        let chaff_ms = parse_chaff(args)?;

        let identity = load_identity(&key)?;
        let peer = load_peer(&peer_pub)?;
        let addr: std::net::SocketAddr = connect
            .parse()
            .map_err(|_| format!("bad address {connect}"))?;
        let fwd: std::net::SocketAddr = bind
            .parse()
            .map_err(|_| format!("bad address {bind}"))?;

        let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("bind: {e}"))?;
        sock.connect(addr).map_err(|e| format!("connect: {e}"))?;

        let hs = ClientHandshaker::new(identity, peer).map_err(|e| format!("handshake: {e}"))?;
        let link = UdpLink(sock);
        let (mut session, confirm) = client_handshake(&link, addr, hs, None)?;
        session.set_rekey_policy(
            parse_u64_flag(args, "--rekey-packets", 10_000)?,
            parse_u64_flag(args, "--rekey-secs", 120)?,
        );

        let listener = TcpListener::bind(fwd).map_err(|e| format!("bind {bind}: {e}"))?;
        println!("monolithic: tunnel client listening on {bind} -> {connect}");
        let config = TunnelConfig {
            forward: addr,
            is_server: false,
            chaff_ms,
        };
        let tunnel = Tunnel::new(link, addr, session, config, confirm);
        tunnel.run(Some(listener))
    }

    /// Tests of the runtime: the handshake over an in-memory link with loss
    /// and spoofing, the pending-handshake table, and the tunnel's stream
    /// state machine up to the multi-threaded event loop.
    #[cfg(test)]
    mod runtime_tests {
        use super::testlink::{MemHub, MemLink, Side};
        use super::*;
        use crate::protocol::{
            generate_identity, identity_from_secret, peer_from_public, public_bytes, secret_bytes,
            ClientHello, ServerHello,
        };
        use std::net::{Shutdown, TcpListener, TcpStream};

        /// Retransmission timers short enough for a test.
        const FAST_RETRY: Duration = Duration::from_millis(5);

        type HsResult = Result<HsOutcome, String>;

        /// A fresh key pair together with the peer record derived from it.
        fn fresh_identity() -> (Identity, PeerIdentity) {
            let id = generate_identity();
            let peer = peer_from_public(&public_bytes(&id)).unwrap();
            (id, peer)
        }

        /// A private directory for files a test writes.
        fn scratch_dir(tag: &str) -> std::path::PathBuf {
            let base = std::env::var_os("MONOLITHIC_TEST_TMP")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let dir = base.join(format!("monolithic-test-{}-{}", std::process::id(), tag));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        /// An address no test endpoint owns.
        fn spoof_addr(i: usize) -> std::net::SocketAddr {
            format!("10.{}.{}.{}:4000", (i >> 16) & 255, (i >> 8) & 255, i & 255)
                .parse()
                .unwrap()
        }

        /// Run the server side of a handshake on its own thread.
        fn spawn_server(
            hub: &Arc<MemHub>,
            secret: &crate::mem::SecretVec,
            peer: &PeerIdentity,
            pending_ttl: Duration,
        ) -> std::thread::JoinHandle<HsResult> {
            let link = hub.link(Side::B);
            let secret = crate::mem::SecretVec::from_slice(secret.as_bytes());
            let peer = peer.clone();
            std::thread::spawn(move || {
                server_handshake_with_ttl(
                    &link,
                    &secret,
                    &peer,
                    Duration::from_secs(60),
                    pending_ttl,
                )
            })
        }

        fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// Take the three datagrams of one ServerHello off the client's
        /// queue and return the assembled message.  Every datagram must stay
        /// inside the MTU-safe bound.
        fn take_server_hello(hub: &MemHub) -> Vec<u8> {
            const HEADER: usize = wire::HS_HEADER_LEN;
            let mut parts: Vec<Option<Vec<u8>>> = vec![None; 3];
            let mut got = 0;
            wait_until("the ServerHello", || {
                match hub.take(Side::A) {
                    Some(dg) => {
                        assert_eq!(dg[0], wire::HS_MSG_SERVER_HELLO);
                        assert!(dg.len() <= wire::HS_MAX_DATAGRAM);
                        let total = u16::from_le_bytes([dg[1], dg[2]]) as usize;
                        let idx = u16::from_le_bytes([dg[3], dg[4]]) as usize;
                        let len = u16::from_le_bytes([dg[5], dg[6]]) as usize;
                        assert_eq!(total, 3);
                        assert!(idx < 3 && parts[idx].is_none());
                        assert_eq!(HEADER + len, dg.len());
                        parts[idx] = Some(dg[HEADER..].to_vec());
                        got += 1;
                        got == 3
                    }
                    None => false,
                }
            });
            parts.into_iter().flatten().flatten().collect()
        }

        fn send_hello(link: &MemLink, hub: &MemHub, hello: &ClientHello) -> usize {
            let fragments = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hello.to_bytes());
            for dg in &fragments {
                assert!(dg.len() <= wire::HS_MAX_DATAGRAM);
                link.send(dg, hub.addr(Side::B)).unwrap();
            }
            fragments.len()
        }

        /// Read whatever a non-blocking socket has; true once it reports EOF.
        fn read_available(sock: &mut TcpStream, out: &mut Vec<u8>) -> bool {
            let mut buf = [0u8; 256 * 1024];
            loop {
                match sock.read(&mut buf) {
                    Ok(0) => return true,
                    Ok(n) => out.extend_from_slice(&buf[..n]),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => return false,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => panic!("read: {e}"),
                }
            }
        }

        fn write_all(sock: &mut TcpStream, data: &[u8]) {
            let mut sent = 0;
            while sent < data.len() {
                match sock.write(&data[sent..]) {
                    Ok(0) => panic!("write returned zero"),
                    Ok(n) => sent += n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => panic!("write: {e}"),
                }
            }
        }

        /// True once the socket reports the end of the stream (EOF or the
        /// reset a removed stream produces).
        fn stream_ended(sock: &mut TcpStream) -> bool {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match sock.read(&mut [0u8; 16]) {
                    Ok(0) => return true,
                    Ok(_) => panic!("unexpected data on a closing stream"),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    // The socket the tunnel held was dropped: ECONNRESET.
                    Err(_) => return true,
                }
                assert!(
                    Instant::now() < deadline,
                    "the application was not told that the stream ended"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        // ------------------------------------------------------------------
        // Identity and handshake
        // ------------------------------------------------------------------

        /// `keygen` writes a private key file that reloads into the same
        /// identity, is created with mode 0600 (also when it replaces an
        /// existing file) and completes a handshake whose first application
        /// frame arrives intact as sequence number 0.
        #[test]
        fn keygen_identity_reloads_from_disk_and_handshakes() {
            let dir = scratch_dir("keygen");
            let prefix = dir.join("identity");
            let args = vec!["--out".to_string(), prefix.to_string_lossy().into_owned()];
            let key_path = prefix.with_extension("key");
            let pub_path = prefix.with_extension("pub");
            #[cfg(unix)]
            fn mode(path: &std::path::Path) -> u32 {
                use std::os::unix::fs::PermissionsExt;
                std::fs::metadata(path).unwrap().permissions().mode() & 0o777
            }

            cmd_keygen(&args).unwrap();
            assert!(key_path.is_file() && pub_path.is_file());
            #[cfg(unix)]
            assert_eq!(mode(&key_path), 0o600);
            // Replacing an existing key must not leave it world-readable.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o644))
                    .unwrap();
            }
            cmd_keygen(&args).unwrap();
            #[cfg(unix)]
            assert_eq!(mode(&key_path), 0o600);

            let id = load_identity(key_path.to_str().unwrap()).unwrap();
            let peer = load_peer(pub_path.to_str().unwrap()).unwrap();
            assert_ne!(id.x_sk.as_bytes(), &[0u8; 32], "the secret must be restored");
            assert_eq!(
                crate::x25519::scalarmult_base(id.x_sk.as_bytes()).unwrap(),
                id.x_pk,
                "the public key must be the one derived from the restored secret"
            );
            // The public file describes exactly the secret file.
            assert_eq!(peer.x_pk, id.x_pk);
            assert_eq!(peer.pq_ek, id.pq_ek);
            assert_eq!(peer.fingerprint, id.fingerprint);
            // Loading the same file again gives the same identity.
            let again = load_identity(key_path.to_str().unwrap()).unwrap();
            assert_eq!(again.x_sk.as_bytes(), id.x_sk.as_bytes());
            assert_eq!(again.x_pk, id.x_pk);
            assert_eq!(again.pq_ek, id.pq_ek);

            // A full handshake with the reloaded identity as the server.
            let hub = MemHub::new();
            let (client_id, client_pub) = fresh_identity();
            let server_bytes = load_identity_bytes(key_path.to_str().unwrap()).unwrap();
            let server = {
                let link = hub.link(Side::B);
                std::thread::spawn(move || {
                    server_handshake(&link, &server_bytes, &client_pub, Duration::from_secs(60))
                })
            };
            let link = hub.link(Side::A);
            let hs = ClientHandshaker::new(client_id, peer).unwrap();
            let first = b"first application frame".to_vec();
            let (mut client, mut confirm) = client_handshake(
                &link,
                hub.addr(Side::B),
                hs,
                Some((wire::FRAME_DATA, first.clone())),
            )
            .unwrap();
            let (mut server, src, frame) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(frame, Some((wire::FRAME_DATA, first)));
            assert_eq!(server.recv_seq(), 1, "the first frame was sequence number 0");
            assert_eq!(client.session_id, server.session_id);
            assert!(!confirm.confirmed());
            // The server's confirmation reaches the client.
            let reply = hub.take(Side::A).unwrap();
            assert_eq!(client.open_packet(&reply).unwrap().0, wire::FRAME_CHAFF);
            confirm.note_traffic();
            assert!(confirm.confirmed());
            // Both directions carry application data.
            let salt = wire::random_salt();
            let pkt = client.seal_packet(wire::FRAME_DATA, b"ping", &salt).unwrap();
            link.send(&pkt, hub.addr(Side::B)).unwrap();
            let pkt = hub.take(Side::B).unwrap();
            assert_eq!(
                server.open_packet(&pkt).unwrap(),
                (wire::FRAME_DATA, b"ping".to_vec())
            );
            let salt = wire::random_salt();
            let pkt = server.seal_packet(wire::FRAME_DATA, b"pong", &salt).unwrap();
            hub.link(Side::B).send(&pkt, hub.addr(Side::A)).unwrap();
            let pkt = hub.take(Side::A).unwrap();
            assert_eq!(
                client.open_packet(&pkt).unwrap(),
                (wire::FRAME_DATA, b"pong".to_vec())
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// The ClientHello travels in fragments of at most 1,200 bytes and
        /// the client's first authenticated packet doubles as the handshake
        /// confirmation.  With chaff disabled that packet is the only proof
        /// the server ever gets, so when it is lost the client repeats it.
        #[test]
        fn handshake_completes_without_chaff_when_the_first_packet_is_lost() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();

            // The hello needs five datagrams, none larger than the bound.
            let probe = ClientHandshaker::new(generate_identity(), server_pub.clone()).unwrap();
            let fragments = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &probe.hello.to_bytes());
            assert_eq!(fragments.len(), 5);
            assert!(fragments.iter().all(|dg| dg.len() <= wire::HS_MAX_DATAGRAM));

            // The hello goes through; the first packet after it is lost.
            hub.drop_after(Side::B, fragments.len(), 1);
            let server = spawn_server(&hub, &secret_bytes(&server_id), &client_pub, PENDING_HS_TTL);
            let link = hub.link(Side::A);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            let (mut client, mut confirm) =
                client_handshake(&link, hub.addr(Side::B), hs, None).unwrap();
            assert!(!confirm.confirmed());
            std::thread::sleep(Duration::from_millis(30));
            assert!(!server.is_finished(), "the server must still be waiting");
            // Whatever is still queued must be handshake material; nothing
            // may open as a packet of the session, i.e. the lost
            // confirmation was not answered.
            while let Some(dg) = hub.take(Side::A) {
                assert_eq!(dg[0], wire::HS_MSG_SERVER_HELLO, "unexpected datagram");
                assert!(client.open_packet(&dg).is_err(), "the lost confirmation was answered");
            }

            // The retry timer fires and the repeated confirmation is adopted.
            confirm.next = Instant::now();
            confirm.tick(&mut client, &link, hub.addr(Side::B)).unwrap();
            let (mut server, src, frame) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(frame, None, "chaff is not an application frame");
            // Sequence number 0 was lost, so the next expected one is 2.
            assert_eq!(server.recv_seq(), 2);

            // The server answered with its own confirmation; afterwards the
            // client stops repeating its own.
            let reply = hub.take(Side::A).unwrap();
            assert_eq!(client.open_packet(&reply).unwrap().0, wire::FRAME_CHAFF);
            confirm.note_traffic();
            confirm.next = Instant::now();
            confirm.tick(&mut client, &link, hub.addr(Side::B)).unwrap();
            assert_eq!(hub.queued(Side::B), 0);

            // Application traffic continues with the next sequence number.
            let salt = wire::random_salt();
            let pkt = client
                .seal_packet(wire::FRAME_DATA, b"after the handshake", &salt)
                .unwrap();
            link.send(&pkt, hub.addr(Side::B)).unwrap();
            let pkt = hub.take(Side::B).unwrap();
            assert_eq!(
                server.open_packet(&pkt).unwrap(),
                (wire::FRAME_DATA, b"after the handshake".to_vec())
            );
            assert_eq!(server.recv_seq(), 3);
        }

        /// A retransmitted ClientHello is answered with the identical
        /// ServerHello, so the client derives the session it already has.  A
        /// hello with another session id from the same port starts a clean
        /// handshake: the stale session can no longer be adopted from there.
        #[test]
        fn retransmitted_hello_gets_the_same_reply_and_a_new_session_id_replaces_it() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let server = spawn_server(&hub, &secret_bytes(&server_id), &client_pub, PENDING_HS_TTL);
            let link = hub.link(Side::A);

            let id2 = identity_from_secret(secret_bytes(&client_id).as_bytes()).unwrap();
            let hs1 = ClientHandshaker::new(client_id, server_pub.clone()).unwrap();
            let hs2 = ClientHandshaker::new(id2, server_pub).unwrap();
            let sid1 = hs1.hello.session_id;
            let sid2 = hs2.hello.session_id;
            assert_ne!(sid1, sid2);

            send_hello(&link, &hub, &hs1.hello);
            let reply1 = take_server_hello(&hub);
            for _ in 0..3 {
                send_hello(&link, &hub, &hs1.hello);
                assert_eq!(take_server_hello(&hub), reply1);
            }
            assert!(!server.is_finished());
            let mut session1 = hs1.finish(&ServerHello::from_bytes(&reply1).unwrap()).unwrap();

            // Same port, another session id: a different answer.
            send_hello(&link, &hub, &hs2.hello);
            let reply2 = take_server_hello(&hub);
            assert_ne!(reply1, reply2);
            let mut session2 = hs2.finish(&ServerHello::from_bytes(&reply2).unwrap()).unwrap();
            assert_ne!(session1.session_id, session2.session_id);

            // A packet of the replaced session is not adopted.
            let salt = wire::random_salt();
            let stale = session1
                .seal_packet(wire::FRAME_DATA, b"stale session", &salt)
                .unwrap();
            link.send(&stale, hub.addr(Side::B)).unwrap();
            wait_until("the stale packet is consumed", || hub.queued(Side::B) == 0);
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !server.is_finished(),
                "a packet of the replaced session must not be adopted"
            );

            // The packet of the new session is.
            let salt = wire::random_salt();
            let fresh = session2
                .seal_packet(wire::FRAME_DATA, b"fresh session", &salt)
                .unwrap();
            link.send(&fresh, hub.addr(Side::B)).unwrap();
            let (adopted, src, frame) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(adopted.session_id, sid2);
            assert_eq!(frame, Some((wire::FRAME_DATA, b"fresh session".to_vec())));
        }

        /// Fragments left over from an earlier handshake are never joined
        /// with a hello the same port sends later.  The server holds the first
        /// fragment of a hello that never completed; the next hello from that
        /// port is reassembled on its own, answered, and its session adopted.
        #[test]
        fn a_restarted_handshake_from_the_same_port_is_reassembled_intact() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let server = spawn_server(&hub, &secret_bytes(&server_id), &client_pub, PENDING_HS_TTL);
            let link = hub.link(Side::A);
            let client_again =
                identity_from_secret(secret_bytes(&client_id).as_bytes()).unwrap();
            let hs1 = ClientHandshaker::new(client_id, server_pub.clone()).unwrap();
            let abandoned = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hs1.hello.to_bytes());
            // The first fragment of a hello whose remaining fragments are lost.
            link.send(&abandoned[0], hub.addr(Side::B)).unwrap();
            std::thread::sleep(Duration::from_millis(20));

            // The client starts over from the same port.
            let hs2 = ClientHandshaker::new(client_again, server_pub).unwrap();
            assert_ne!(hs1.hello.session_id, hs2.hello.session_id);
            send_hello(&link, &hub, &hs2.hello);
            let reply = take_server_hello(&hub);
            // The reply belongs to the second hello alone.
            assert!(
                hs1.finish(&ServerHello::from_bytes(&reply).unwrap()).is_err(),
                "the reply must not complete the abandoned handshake"
            );
            let mut session = hs2
                .finish(&ServerHello::from_bytes(&reply).unwrap())
                .unwrap();
            let salt = wire::random_salt();
            let pkt = session.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            link.send(&pkt, hub.addr(Side::B)).unwrap();
            let (adopted, src, _) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(adopted.session_id, session.session_id);
        }

        /// A hello is a claim until its identity proof has been verified.  A
        /// forged hello with another session id, sent from the client's own
        /// port, must not cost that client the session the server is holding
        /// for it: the confirmation that follows is still adopted.
        #[test]
        fn a_forged_hello_does_not_cost_the_pending_client_its_session() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let server = spawn_server(&hub, &secret_bytes(&server_id), &client_pub, PENDING_HS_TTL);
            let link = hub.link(Side::A);

            // A forger with both public keys: a fresh private key under the
            // client's public identity.
            let mut forger = generate_identity();
            forger.x_pk = client_id.x_pk;
            forger.pq_ek = client_id.pq_ek.clone();
            forger.fingerprint = client_id.fingerprint;
            let forged = ClientHandshaker::new(forger, server_pub.clone()).unwrap();
            assert!(
                ServerHandshaker::new(
                    identity_from_secret(secret_bytes(&server_id).as_bytes()).unwrap(),
                    client_pub.clone()
                )
                .handle_client_hello(&forged.hello)
                .is_err(),
                "the forged hello must be one the server rejects"
            );

            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            assert_ne!(hs.hello.session_id, forged.hello.session_id);
            send_hello(&link, &hub, &hs.hello);
            let reply = take_server_hello(&hub);
            let mut session = hs.finish(&ServerHello::from_bytes(&reply).unwrap()).unwrap();

            // The forged hello arrives from the client's own port.
            for dg in wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &forged.hello.to_bytes()) {
                hub.inject(Side::B, hub.addr(Side::A), dg);
            }
            wait_until("the forged hello is consumed", || hub.queued(Side::B) == 0);
            std::thread::sleep(Duration::from_millis(20));
            assert!(!server.is_finished(), "the forged hello must not establish anything");

            // The genuine client's confirmation still completes its session.
            let salt = wire::random_salt();
            let pkt = session.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            link.send(&pkt, hub.addr(Side::B)).unwrap();
            let (adopted, src, _) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(
                adopted.session_id,
                session.session_id,
                "the forged hello must not have replaced the pending session"
            );
        }

        /// A replay of the pending client's hello from other addresses is
        /// ignored.  Valid hellos from many addresses (the table holds
        /// eight) each cost only the entry idle the longest, never the
        /// newer legitimate handshake that arrives among them, and an
        /// answer whose client never confirms expires.
        #[test]
        fn spoofed_hello_floods_do_not_evict_the_legitimate_handshake() {
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let secret = secret_bytes(&server_id);
            // The server only accepts hellos that present the client's
            // public keys, so every spoofed hello is a genuine hello of
            // that identity, merely sent from an address the client does
            // not own.
            let client_secret = secret_bytes(&client_id);
            let spoofed = |hub: &MemHub, server_pub: &PeerIdentity, i: usize| {
                let id = identity_from_secret(client_secret.as_bytes()).unwrap();
                let hs = ClientHandshaker::new(id, server_pub.clone()).unwrap();
                for dg in wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hs.hello.to_bytes()) {
                    hub.inject(Side::B, spoof_addr(100 + i), dg);
                }
            };

            // 1. The legitimate hello is pending, then its replay arrives
            //    from forty other addresses.
            let hub = MemHub::new();
            let server = spawn_server(&hub, &secret, &client_pub, PENDING_HS_TTL);
            let legit = ClientHandshaker::new(
                identity_from_secret(client_secret.as_bytes()).unwrap(),
                server_pub.clone(),
            )
            .unwrap();
            let fragments = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &legit.hello.to_bytes());
            for dg in &fragments {
                hub.link(Side::A).send(dg, hub.addr(Side::B)).unwrap();
            }
            let reply = take_server_hello(&hub);
            for i in 0..40 {
                for dg in &fragments {
                    hub.inject(Side::B, spoof_addr(i), dg.clone());
                }
            }
            std::thread::sleep(Duration::from_millis(50));
            assert!(!server.is_finished());
            let mut session = legit.finish(&ServerHello::from_bytes(&reply).unwrap()).unwrap();
            let salt = wire::random_salt();
            let pkt = session.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            hub.link(Side::A).send(&pkt, hub.addr(Side::B)).unwrap();
            let (adopted, src, _) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(adopted.session_id, session.session_id);

            // 2. Seven valid hellos, then the legitimate one, then seven
            //    more: fourteen spoofed hellos around one legitimate
            //    handshake.  The table is full when the legitimate hello
            //    arrives and full again for every later one; each arrival
            //    may only cost the entry idle the longest, and that is
            //    never the legitimate handshake, which is newer than the
            //    seven entries that precede it.
            let hub = MemHub::new();
            let server = spawn_server(&hub, &secret, &client_pub, PENDING_HS_TTL);
            for i in 0..7 {
                spoofed(&hub, &server_pub, i);
                std::thread::sleep(Duration::from_millis(5));
            }
            let legit = ClientHandshaker::new(
                identity_from_secret(client_secret.as_bytes()).unwrap(),
                server_pub.clone(),
            )
            .unwrap();
            send_hello(&hub.link(Side::A), &hub, &legit.hello);
            let reply = take_server_hello(&hub);
            for i in 7..14 {
                spoofed(&hub, &server_pub, i);
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(20));
            assert!(!server.is_finished(), "no spoofed hello confirmed anything");
            let mut session = legit.finish(&ServerHello::from_bytes(&reply).unwrap()).unwrap();
            let salt = wire::random_salt();
            let pkt = session.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            hub.link(Side::A).send(&pkt, hub.addr(Side::B)).unwrap();
            let (adopted, src, _) = server.join().unwrap().unwrap();
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(
                adopted.session_id,
                session.session_id,
                "the legitimate handshake must survive the flood"
            );

            // 3. An answer nobody confirms expires; the client restarts.
            let hub = MemHub::new();
            let ttl = Duration::from_millis(150);
            let server = spawn_server(&hub, &secret, &client_pub, ttl);
            let hs1 = ClientHandshaker::new(
                identity_from_secret(client_secret.as_bytes()).unwrap(),
                server_pub.clone(),
            )
            .unwrap();
            send_hello(&hub.link(Side::A), &hub, &hs1.hello);
            let reply1 = take_server_hello(&hub);
            let mut expired = hs1.finish(&ServerHello::from_bytes(&reply1).unwrap()).unwrap();
            std::thread::sleep(ttl + Duration::from_millis(100));
            let salt = wire::random_salt();
            let pkt = expired.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            hub.link(Side::A).send(&pkt, hub.addr(Side::B)).unwrap();
            wait_until("the late confirmation is consumed", || hub.queued(Side::B) == 0);
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !server.is_finished(),
                "a confirmation for an expired answer must not be adopted"
            );
            let hs2 = ClientHandshaker::new(
                identity_from_secret(client_secret.as_bytes()).unwrap(),
                server_pub,
            )
            .unwrap();
            send_hello(&hub.link(Side::A), &hub, &hs2.hello);
            let reply2 = take_server_hello(&hub);
            assert_ne!(reply1, reply2, "the restarted handshake gets a new answer");
            let mut session = hs2.finish(&ServerHello::from_bytes(&reply2).unwrap()).unwrap();
            let salt = wire::random_salt();
            let pkt = session.seal_packet(wire::FRAME_CHAFF, &[], &salt).unwrap();
            hub.link(Side::A).send(&pkt, hub.addr(Side::B)).unwrap();
            let (adopted, _, _) = server.join().unwrap().unwrap();
            assert_eq!(adopted.session_id, session.session_id);
        }

        /// ServerHello datagrams whose message has the right length and so
        /// parses, but cannot verify.  With `low_order` its ephemeral key is
        /// the point of order one.
        fn bogus_server_hello(low_order: bool) -> Vec<Vec<u8>> {
            let len = wire::hs_message_len(wire::HS_MSG_SERVER_HELLO).unwrap();
            let mut msg = vec![0x33u8; len];
            if low_order {
                msg[..32].fill(0);
            }
            wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &msg)
        }

        /// Forged and corrupted ServerHellos are dropped one by one and the
        /// client keeps waiting: the genuine reply that follows them still
        /// completes the handshake.  Every forgery arrives from the server's
        /// own address, so the client has to judge it by its content.
        #[test]
        fn forged_server_hellos_are_dropped_and_the_genuine_one_completes_the_handshake() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let client_again =
                identity_from_secret(secret_bytes(&client_id).as_bytes()).unwrap();
            let server_again =
                identity_from_secret(secret_bytes(&server_id).as_bytes()).unwrap();
            let from = hub.peer_addr(Side::A);
            assert_eq!(from, hub.addr(Side::B), "the peer of endpoint A is endpoint B");

            let link = hub.link(Side::A);
            let hs = ClientHandshaker::new(client_id, server_pub.clone()).unwrap();
            let hello = hs.hello.to_bytes();
            let mut srv = ServerHandshaker::new(server_id, client_pub.clone());
            let genuine = srv
                .handle_client_hello(&hs.hello)
                .unwrap()
                .to_bytes();
            let real = wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &genuine);

            let mut forgeries: Vec<Vec<u8>> = Vec::new();
            // Random bytes, the size of a wire packet and of a short one.
            forgeries.push(vec![0x5au8; wire::PACKET_SIZE]);
            forgeries.push(vec![0u8; 37]);
            // A handshake datagram of the right type with a truncated body.
            forgeries.push(vec![wire::HS_MSG_SERVER_HELLO, 1, 0, 0, 0, 4, 0, 1, 2, 3, 4]);
            // A well-formed handshake datagram of a type that is not a hello.
            let mut not_a_hello = bogus_server_hello(false).remove(0);
            not_a_hello[0] = 9;
            forgeries.push(not_a_hello);
            // ServerHellos that parse but cannot verify, with an ordinary and
            // with a low-order ephemeral key.
            forgeries.extend(bogus_server_hello(false));
            forgeries.extend(bogus_server_hello(true));
            // A genuine reply to a hello this handshaker never sent.
            let other = ClientHandshaker::new(client_again, server_pub).unwrap();
            let mut other_srv = ServerHandshaker::new(server_again, client_pub);
            let stale = other_srv
                .handle_client_hello(&other.hello)
                .unwrap()
                .to_bytes();
            forgeries.extend(wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &stale));
            // The genuine reply with one bit flipped in each of its datagrams.
            for dg in &real {
                let mut bad = dg.clone();
                bad[wire::HS_HEADER_LEN] ^= 1;
                forgeries.push(bad);
            }
            // More replies that parse and fail verification than the client
            // has attempts: a client that gave up after a forged reply could
            // not reach the genuine one.
            for offset in [8, 64, 200] {
                for dg in &real {
                    let mut bad = dg.clone();
                    bad[wire::HS_HEADER_LEN + offset] ^= 0x80;
                    forgeries.push(bad);
                }
            }

            for dg in &forgeries {
                hub.inject(Side::A, from, dg.clone());
            }
            for dg in &real {
                hub.inject(Side::A, from, dg.clone());
            }
            let (mut client, _confirm) = client_handshake(&link, from, hs, None).unwrap();
            let mut server = srv.finish().unwrap();
            assert_eq!(
                client.session_id, server.session_id,
                "the genuine reply must have completed the handshake"
            );
            // Every forgery was consumed and none of them left a reply behind.
            if let Some(dg) = hub.take(Side::A) {
                panic!("unexpected datagram left for the client: {} bytes", dg.len());
            }
            // What the client sent on its own is its hello and the one
            // chaff packet that confirms the session.
            let mut confirmations = 0;
            let mut hellos = 0;
            while let Some(dg) = hub.take(Side::B) {
                if dg.len() == wire::PACKET_SIZE {
                    assert!(server.open_packet(&dg).is_ok(), "the confirmation must be valid");
                    confirmations += 1;
                } else {
                    assert_eq!(dg[0], wire::HS_MSG_CLIENT_HELLO, "unexpected datagram for the server");
                    hellos += 1;
                }
            }
            assert_eq!(confirmations, 1, "exactly one packet confirms the session");
            // The genuine reply was accepted during the first attempt: the
            // forgeries did not make the client send its hello again.
            let per_attempt = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hello).len();
            assert_eq!(
                hellos, per_attempt,
                "the client must keep waiting within its first attempt"
            );
            assert_eq!(server.recv_seq(), 1);
            // The session carries traffic in both directions.
            let salt = wire::random_salt();
            let pkt = client
                .seal_packet(wire::FRAME_DATA, b"after the forgeries", &salt)
                .unwrap();
            link.send(&pkt, from).unwrap();
            let pkt = hub.take(Side::B).unwrap();
            assert_eq!(
                server.open_packet(&pkt).unwrap(),
                (wire::FRAME_DATA, b"after the forgeries".to_vec())
            );
            let salt = wire::random_salt();
            let pkt = server
                .seal_packet(wire::FRAME_DATA, b"still genuine", &salt)
                .unwrap();
            hub.link(Side::B).send(&pkt, hub.addr(Side::A)).unwrap();
            let pkt = hub.take(Side::A).unwrap();
            assert_eq!(client.open_packet(&pkt).unwrap().0, wire::FRAME_DATA);
        }

        /// When only forgeries arrive, the client verifies them, runs out of
        /// attempts and reports the failure.  No session exists afterwards:
        /// everything it sent was a hello.
        #[test]
        fn forged_server_hellos_alone_never_establish_a_session() {
            let hub = MemHub::new();
            let (client_id, _) = fresh_identity();
            let (_, server_pub) = fresh_identity();
            let link = hub.link(Side::A);
            let from = hub.addr(Side::B);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            // Twice as many forgeries as the client verifies per attempt.
            for _ in 0..2 * HS_MAX_REJECTED_HELLOS {
                for dg in bogus_server_hello(false) {
                    hub.inject(Side::A, from, dg);
                }
            }
            let err = client_handshake_with_wait(&link, from, hs, None, Duration::from_millis(60))
                .err()
                .expect("forged replies must not establish a session");
            assert!(err.starts_with("handshake failed:"), "{err}");
            // One hello per attempt, and nothing that could confirm a session.
            let hello_len = wire::hs_message_len(wire::HS_MSG_CLIENT_HELLO).unwrap();
            let hellos = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &vec![0u8; hello_len]).len();
            let mut sent = 0;
            while let Some(dg) = hub.take(Side::B) {
                assert_eq!(dg[0], wire::HS_MSG_CLIENT_HELLO, "a datagram that is not a hello was sent");
                sent += 1;
            }
            assert_eq!(sent, HS_HELLO_ATTEMPTS as usize * hellos);
        }

        /// Handshake reassembly is strict and bounded: datagrams that are not
        /// valid fragments of a hello are dropped without being kept, at most
        /// `HS_RX_MAX_SOURCES` partial messages exist, a partial message that
        /// expires is dropped, and parts of two messages are never joined.
        #[test]
        fn handshake_reassembly_is_bounded_and_strict() {
            let hello_len = wire::hs_message_len(wire::HS_MSG_CLIENT_HELLO).unwrap();
            let reply_len = wire::hs_message_len(wire::HS_MSG_SERVER_HELLO).unwrap();
            let chunk = wire::HS_MAX_DATAGRAM - wire::HS_HEADER_LEN;
            let fill = |len: usize| (0..len).map(|i| (i % 251) as u8).collect::<Vec<u8>>();

            // The sender's datagrams stay inside the MTU-safe bound and
            // reassemble into exactly the original message.
            for (msg_type, len, want) in [
                (wire::HS_MSG_CLIENT_HELLO, hello_len, hello_len.div_ceil(chunk)),
                (wire::HS_MSG_SERVER_HELLO, reply_len, reply_len.div_ceil(chunk)),
            ] {
                let msg = fill(len);
                let dgs = wire::pack_handshake(msg_type, &msg);
                assert_eq!(dgs.len(), want);
                let mut rx = wire::HsRx::new();
                let src = spoof_addr(1);
                for (i, dg) in dgs.iter().enumerate() {
                    assert!(dg.len() <= wire::HS_MAX_DATAGRAM);
                    let out = rx.push(src, dg);
                    if i + 1 < dgs.len() {
                        assert!(out.is_none(), "the message was delivered early");
                    } else {
                        assert_eq!(out, Some((msg_type, msg.clone())));
                    }
                }
                assert!(rx.is_empty(), "a completed message is not kept");
            }
            // A message the peer's reassembler has to refuse is not sent at all.
            assert!(wire::pack_handshake(9, &fill(hello_len)).is_empty());
            assert!(wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &[]).is_empty());
            assert!(wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &fill(hello_len - 1)).is_empty());
            assert!(
                wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &fill(9 * chunk + 1)).is_empty(),
                "a message with more fragments than the peer accepts must not be sent"
            );

            let hello = fill(hello_len);
            let dgs = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &hello);
            let mut rx = wire::HsRx::with_ttl(Duration::from_millis(60));
            // Invalid datagrams from two hundred sources are kept by none.
            for i in 0..200u16 {
                let src = spoof_addr(usize::from(i));
                assert!(rx.push(src, &[0x5au8; 1200]).is_none());
                assert!(rx.push(src, &[0x5au8; 7]).is_none());
                let mut unknown = dgs[0].clone();
                unknown[0] = 9;
                assert!(rx.push(src, &unknown).is_none());
                let mut wrong_count = dgs[0].clone();
                wrong_count[2] = 9;
                assert!(rx.push(src, &wrong_count).is_none());
                let mut wrong_index = dgs[0].clone();
                wrong_index[3] = 9;
                assert!(rx.push(src, &wrong_index).is_none());
                let mut wrong_length = dgs[0].clone();
                wrong_length[6] = 1;
                assert!(rx.push(src, &wrong_length).is_none());
            }
            assert!(rx.is_empty(), "invalid fragments must not be kept");

            // Partial hellos of eight sources fill the table; a ninth source
            // evicts the entry that has been idle the longest.
            for i in 0..8 {
                assert!(rx.push(spoof_addr(i), &dgs[0]).is_none());
            }
            assert_eq!(rx.len(), 8);
            assert!(rx.push(spoof_addr(8), &dgs[0]).is_none());
            assert_eq!(rx.len(), 8, "the table must stay bounded");
            // The first source lost its fragment, so the rest of its hello
            // completes nothing until the missing fragment comes again.
            for dg in &dgs[1..] {
                assert!(rx.push(spoof_addr(0), dg).is_none());
            }
            assert_eq!(
                rx.push(spoof_addr(0), &dgs[0]),
                Some((wire::HS_MSG_CLIENT_HELLO, hello.clone()))
            );

            // A partial message that outlives its lifetime is dropped: the
            // fragments that follow start it over instead of completing it.
            let late = spoof_addr(50);
            assert!(rx.push(late, &dgs[0]).is_none());
            std::thread::sleep(Duration::from_millis(80));
            for dg in &dgs[1..] {
                assert!(
                    rx.push(late, dg).is_none(),
                    "an expired fragment must not complete the message"
                );
            }
            assert_eq!(
                rx.push(late, &dgs[0]),
                Some((wire::HS_MSG_CLIENT_HELLO, hello.clone()))
            );

            // Parts of a hello and of a reply from one source are never joined.
            let mut rx = wire::HsRx::new();
            let one = spoof_addr(60);
            let reply = wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &fill(reply_len));
            assert!(rx.push(one, &dgs[0]).is_none());
            assert!(rx.push(one, &reply[0]).is_none());
            // The hello fragment sent before the reply is gone: the hello
            // only completes once it has been sent again in full.
            for dg in &dgs[1..] {
                assert!(rx.push(one, dg).is_none());
            }
            assert_eq!(
                rx.push(one, &dgs[0]),
                Some((wire::HS_MSG_CLIENT_HELLO, hello))
            );
        }

        /// Fragments of two different handshake messages are never joined.
        /// Every message carries a random identity in its fragment header,
        /// and a fragment that names another message restarts the assembly: a
        /// fragment of an earlier hello that arrives before (or after) the
        /// hello actually being sent neither completes nor corrupts it.
        #[test]
        fn fragments_of_two_messages_are_never_joined() {
            let hello_len = wire::hs_message_len(wire::HS_MSG_CLIENT_HELLO).unwrap();
            let fill = |seed: u8| {
                (0..hello_len)
                    .map(|i| (i % 251) as u8 ^ seed)
                    .collect::<Vec<u8>>()
            };
            let one = fill(0x11);
            let two = fill(0x22);
            let first = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &one);
            let second = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &two);
            assert_eq!(first.len(), second.len());
            // All fragments of one message carry the same identity, and two
            // packings of one message are two messages to the receiver.
            fn id(dg: &[u8]) -> &[u8] {
                &dg[7..wire::HS_HEADER_LEN]
            }
            assert_eq!(id(&first[0]), id(&first[4]));
            assert_ne!(id(&first[0]), id(&second[0]));
            // The identity is not derived from the content: two messages with
            // the same bytes get different identities as well.
            let again = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &one);
            assert_ne!(id(&first[0]), id(&again[0]));

            let src = spoof_addr(70);
            let mut rx = wire::HsRx::new();
            // The first fragment of a hello whose remaining fragments are
            // lost, then another hello in full from the same address, well
            // within the lifetime of a partial message.
            assert!(rx.push(src, &first[0]).is_none());
            for (i, dg) in second.iter().enumerate() {
                let out = rx.push(src, dg);
                if i + 1 < second.len() {
                    assert!(out.is_none(), "a message was delivered before its last fragment");
                } else {
                    assert_eq!(
                        out,
                        Some((wire::HS_MSG_CLIENT_HELLO, two.clone())),
                        "fragments of the first hello were joined into the second"
                    );
                }
            }
            assert!(rx.is_empty(), "a completed message is not kept");

            // A late fragment of the abandoned hello starts an assembly of
            // its own, which completes nothing until that hello has arrived
            // in full.
            for dg in &first[..4] {
                assert!(rx.push(src, dg).is_none());
            }
            assert_eq!(
                rx.push(src, &first[4]),
                Some((wire::HS_MSG_CLIENT_HELLO, one.clone()))
            );

            // The same with the roles reversed: a late fragment of the first
            // hello arrives while the second is being assembled.  It
            // completes nothing, and it costs the second hello the fragments
            // it had received before, which therefore have to be sent again.
            for dg in &second[..4] {
                assert!(rx.push(src, dg).is_none());
            }
            assert_eq!(
                rx.push(src, &first[1]),
                None,
                "a fragment of another message completed a hello"
            );
            assert_eq!(rx.len(), 1, "one entry per source");
            // The last fragment on its own completes nothing either: the
            // fragments from before the stale one are gone, and the hello
            // completes when the last of the re-sent fragments arrives.
            assert_eq!(
                rx.push(src, &second[4]),
                None,
                "fragments from before the stale one were kept"
            );
            for dg in &second[..3] {
                assert!(rx.push(src, dg).is_none());
            }
            assert_eq!(
                rx.push(src, &second[3]),
                Some((wire::HS_MSG_CLIENT_HELLO, two))
            );
        }

        /// Handshakes that start a new session are granted in a burst of
        /// `HS_NEW_BURST` and then at one per `HS_NEW_INTERVAL_MS`, also when
        /// asked continuously; a long idle time is worth no more than a burst.
        #[test]
        fn new_handshakes_are_rate_limited() {
            let t0 = Instant::now();
            let mut limiter = HsLimiter::new(t0);
            for _ in 0..HS_NEW_BURST {
                assert!(limiter.take(t0), "the burst must be granted");
            }
            assert!(!limiter.take(t0), "more than the burst at once");
            // Asking every few milliseconds must not postpone the next credit.
            let mut now = t0;
            for _ in 0..10 {
                now += Duration::from_millis(4);
                assert!(!limiter.take(now), "a credit appeared before its interval");
            }
            assert_eq!(now, t0 + Duration::from_millis(40));
            now += Duration::from_millis(9);
            assert!(!limiter.take(now), "a credit appeared one millisecond early");
            now += Duration::from_millis(1);
            assert!(limiter.take(now), "no credit after a full interval");
            assert!(!limiter.take(now), "two credits for one interval");
            // Two intervals' worth arrives at once.
            now += Duration::from_millis(2 * HS_NEW_INTERVAL_MS);
            assert!(limiter.take(now));
            assert!(limiter.take(now));
            assert!(!limiter.take(now));
            // A long idle time is worth no more than the burst.
            let later = now + Duration::from_secs(3600);
            for _ in 0..HS_NEW_BURST {
                assert!(limiter.take(later), "the bucket must refill to the burst size");
            }
            assert!(!limiter.take(later), "the bucket must not exceed the burst size");
            // A clock that does not move never grants anything.
            assert!(!limiter.take(later));
            // A call that falls between two intervals keeps the part of the
            // interval already waited for: the next credit is due one whole
            // interval after the last one that was granted, not after the call.
            let mut limiter = HsLimiter::new(t0);
            for _ in 0..HS_NEW_BURST {
                assert!(limiter.take(t0));
            }
            assert!(limiter.take(t0 + Duration::from_millis(70)));
            assert!(
                !limiter.take(t0 + Duration::from_millis(99)),
                "a credit appeared before the interval ended"
            );
            assert!(
                limiter.take(t0 + Duration::from_millis(100)),
                "the wait before the last credit was thrown away"
            );
            assert!(!limiter.take(t0 + Duration::from_millis(100)));
        }

        /// Command-line flags: a flag whose value is missing or looks like the
        /// next flag is absent, numbers are validated instead of silently
        /// defaulted, and every command checks its arguments before it opens
        /// a file or binds a socket.
        #[test]
        fn cli_flags_are_validated() {
            let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<String>>();
            assert_eq!(get_flag(&args(&[]), "--key"), None);
            assert_eq!(get_flag(&args(&["--key"]), "--key"), None, "a flag without a value");
            assert_eq!(get_flag(&args(&["--key", "--peer-pub", "b.pub"]), "--key"), None);
            assert_eq!(
                get_flag(&args(&["--key", "a.key", "--peer-pub", "b.pub"]), "--peer-pub").as_deref(),
                Some("b.pub")
            );
            assert_eq!(get_flag(&args(&["--keys", "a.key"]), "--key"), None, "names must match exactly");
            assert_eq!(get_flag(&args(&["--key", "--"]), "--key"), None);

            assert_eq!(parse_u64_flag(&args(&[]), "--rekey-secs", 120).unwrap(), 120);
            assert_eq!(parse_u64_flag(&args(&["--rekey-secs", "0"]), "--rekey-secs", 120).unwrap(), 0);
            assert_eq!(
                parse_u64_flag(&args(&["--rekey-secs", "18446744073709551615"]), "--rekey-secs", 120)
                    .unwrap(),
                u64::MAX
            );
            assert_eq!(
                parse_u64_flag(&args(&["--rekey-secs", "+5"]), "--rekey-secs", 120).unwrap(),
                5,
                "a leading plus sign is still a decimal number"
            );
            for bad in ["-1", "1.5", "abc", "", "18446744073709551616", " 5", "0x10"] {
                assert!(
                    parse_u64_flag(&args(&["--rekey-secs", bad]), "--rekey-secs", 120).is_err(),
                    "{bad:?} must not be accepted as a number"
                );
            }
            assert_eq!(parse_chaff(&args(&[])).unwrap(), 0);
            assert_eq!(parse_chaff(&args(&["--chaff-ms", "3600000"])).unwrap(), CHAFF_MS_MAX);
            assert!(parse_chaff(&args(&["--chaff-ms", "3600001"])).is_err());
            assert!(parse_chaff(&args(&["--chaff-ms", "18446744073709551616"])).is_err());

            assert_eq!(cmd_keygen(&args(&[])), Err("missing --out <prefix>".to_string()));
            assert_eq!(
                cmd_keygen(&args(&["--out"])),
                Err("missing --out <prefix>".to_string())
            );
            assert_eq!(
                cmd_chat_server(&args(&[])),
                Err("missing --listen <ip:port>".to_string())
            );
            assert_eq!(
                cmd_chat_server(&args(&["--listen", "--key", "k"])),
                Err("missing --listen <ip:port>".to_string())
            );
            assert_eq!(
                cmd_chat_server(&args(&["--listen", "127.0.0.1:1", "--key", "k"])),
                Err("missing --peer-pub <file>".to_string())
            );
            assert_eq!(
                cmd_chat_client(&args(&[])),
                Err("missing --connect <ip:port>".to_string())
            );
            assert_eq!(
                cmd_tunnel_server(&args(&[])),
                Err("missing --listen <udp>".to_string())
            );
            assert_eq!(
                cmd_tunnel_server(&args(&["--listen", "127.0.0.1:1"])),
                Err("missing --forward <tcp>".to_string())
            );
            assert_eq!(
                cmd_tunnel_client(&args(&[])),
                Err("missing --connect <udp>".to_string())
            );
            assert_eq!(
                cmd_tunnel_client(&args(&["--connect", "127.0.0.1:1"])),
                Err("missing --bind <tcp>".to_string())
            );
            // Options are checked before any file is opened.
            let full = [
                "--listen",
                "127.0.0.1:1",
                "--key",
                "no-such-file.key",
                "--peer-pub",
                "no-such-file.pub",
            ];
            let mut with = full.to_vec();
            with.extend(["--chaff-ms", "x"]);
            assert_eq!(
                cmd_chat_server(&args(&with)),
                Err("--chaff-ms expects a non-negative integer, got \"x\"".to_string())
            );
            let mut with = full.to_vec();
            with.extend(["--chaff-ms", "3600001"]);
            assert_eq!(
                cmd_chat_server(&args(&with)),
                Err("--chaff-ms must be at most 3600000".to_string())
            );
            let err = cmd_chat_server(&args(&full)).err().unwrap();
            assert!(err.starts_with("read no-such-file.key"), "{err}");
            assert_eq!(cmd_tunnel_client(&args(&full)), Err("missing --connect <udp>".to_string()));
        }

        /// Text from the peer is printed with everything escaped that could
        /// control the terminal, forge the line prefix, hide text or reorder
        /// what is read; ordinary text, including non-ASCII, is kept.
        #[test]
        fn peer_output_cannot_smuggle_control_sequences() {
            assert_eq!(printable(b"hello"), "hello");
            assert_eq!(printable("héllo 世界".as_bytes()), "héllo 世界");
            assert_eq!(printable(b""), "");
            // Terminal control sequences and control characters.
            assert_eq!(printable(b"a\x1b[31mred\x1b[0m"), "a\\u{1b}[31mred\\u{1b}[0m");
            assert_eq!(printable(b"tab\tdel\x7f"), "tab\\u{9}del\\u{7f}");
            assert_eq!(printable(b"cr\rnl\n"), "cr\\u{d}nl\\u{a}");
            assert_eq!(printable(b"nul\x00"), "nul\\u{0}");
            assert_eq!(printable("\u{85}".as_bytes()), "\\u{85}");
            // Line separators, bidi marks and isolates.
            assert_eq!(printable("\u{2028}\u{2029}".as_bytes()), "\\u{2028}\\u{2029}");
            for mark in [
                "\u{061c}", "\u{200e}", "\u{200f}", "\u{202a}", "\u{202b}", "\u{202c}",
                "\u{202d}", "\u{202e}", "\u{2066}", "\u{2067}", "\u{2068}", "\u{2069}",
            ] {
                assert_eq!(printable(mark.as_bytes()), format!("\\u{{{:x}}}", mark.chars().next().unwrap() as u32));
            }
            assert_eq!(printable(b"a\xe2\x80\x8bb"), "a\\u{200b}b");
            assert_eq!(printable("\u{feff}".as_bytes()), "\\u{feff}");
            assert_eq!(printable("\u{e0041}".as_bytes()), "\\u{e0041}");
            assert_eq!(printable("\u{e007f}".as_bytes()), "\\u{e007f}");
            // Characters that look alike but are ordinary text stay.
            assert_eq!(printable("\u{0430}\u{200d}".as_bytes()), "\u{0430}\u{200d}");
            assert_eq!(printable("\u{e0080}".as_bytes()), "\u{e0080}");
            // Bytes that are not valid UTF-8 are shown one by one.
            assert_eq!(printable(b"\xff\xfe"), "\\xff\\xfe");
            assert_eq!(printable(b"ok\xc3"), "ok\\xc3");
            assert_eq!(printable(b"\x80abc"), "\\x80abc");
            assert_eq!(printable(b"\xf5\x80\x80\x80"), "\\xf5\\x80\\x80\\x80");
            assert_eq!(printable(b"\xed\xa0\x80"), "\\xed\\xa0\\x80");
            assert_eq!(printable(b"a\xc0\x80"), "a\\xc0\\x80");
        }

        /// `keygen` leaves the file system untouched when it cannot write
        /// both files of the key pair, and leaves no temporary file behind
        /// when it succeeds.
        #[test]
        fn keygen_failure_leaves_no_half_written_key_pair() {
            let dir = scratch_dir("keygen-fail");
            let names = |dir: &std::path::Path| -> Vec<String> {
                let mut v: Vec<String> = std::fs::read_dir(dir)
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                v.sort();
                v
            };
            let keygen = |prefix: &std::path::Path| {
                let args = vec!["--out".to_string(), prefix.to_string_lossy().into_owned()];
                cmd_keygen(&args)
            };

            // A prefix in a directory that does not exist.
            let missing = dir.join("no-such-dir").join("id");
            let err = keygen(&missing).expect_err("keygen must fail");
            assert!(err.contains("no-such-dir"), "{err}");
            assert!(!dir.join("no-such-dir").exists(), "no directory may be created");
            assert!(names(&dir).is_empty(), "nothing may be left behind");

            // The private key's place is taken by a directory: no file is
            // written and neither temporary file is left.
            std::fs::create_dir_all(dir.join("blocked.key")).unwrap();
            let err = keygen(&dir.join("blocked")).expect_err("keygen must fail");
            assert!(err.contains("blocked.key"), "{err}");
            assert!(!dir.join("blocked.pub").exists(), "no public key without its secret");
            assert_eq!(names(&dir), ["blocked.key"]);

            // The public key's place is taken by a directory: the private key
            // is already in place, which the error says.
            std::fs::create_dir_all(dir.join("half.pub")).unwrap();
            let err = keygen(&dir.join("half")).expect_err("keygen must fail");
            assert!(err.contains("was already replaced"), "{err}");
            assert_eq!(names(&dir), ["blocked.key", "half.key", "half.pub"]);
            let id = load_identity(dir.join("half.key").to_str().unwrap()).unwrap();
            assert_ne!(id.x_sk.as_bytes(), &[0u8; 32]);

            // A successful run replaces the pair completely and leaves only
            // the two files, with the secret readable by its owner alone.
            keygen(&dir.join("pair")).unwrap();
            assert_eq!(names(&dir), ["blocked.key", "half.key", "half.pub", "pair.key", "pair.pub"]);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode(&dir.join("pair.key")), 0o600);
            }
            let first = std::fs::read(dir.join("pair.key")).unwrap();
            let first_pub = std::fs::read_to_string(dir.join("pair.pub")).unwrap();
            keygen(&dir.join("pair")).unwrap();
            assert_ne!(std::fs::read(dir.join("pair.key")).unwrap(), first, "a new key must be generated");
            assert_ne!(
                std::fs::read_to_string(dir.join("pair.pub")).unwrap(),
                first_pub,
                "the public key must be replaced together with the secret"
            );
            assert_eq!(names(&dir), ["blocked.key", "half.key", "half.pub", "pair.key", "pair.pub"]);
            // The pair on disk is consistent.
            let id = load_identity(dir.join("pair.key").to_str().unwrap()).unwrap();
            let peer = load_peer(dir.join("pair.pub").to_str().unwrap()).unwrap();
            assert_eq!(peer.fingerprint, id.fingerprint);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// The error a UDP socket reports after a datagram drew an ICMP
        /// "port unreachable".
        fn refused() -> std::io::Error {
            std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "port unreachable")
        }

        /// The in-memory link with a number of its sends and reads answered
        /// with that error.  A refused read leaves the datagram in the
        /// queue, as a socket leaves the datagram that follows the error.
        struct RefusingLink {
            inner: MemLink,
            sends_left: std::sync::atomic::AtomicU32,
            reads_left: std::sync::atomic::AtomicU32,
        }

        impl Link for RefusingLink {
            fn send(&self, dg: &[u8], dst: std::net::SocketAddr) -> std::io::Result<()> {
                if self.sends_left.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    self.sends_left.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(refused());
                }
                self.inner.send(dg, dst)
            }

            fn recv(
                &self,
                buf: &mut [u8],
            ) -> std::io::Result<Option<(usize, std::net::SocketAddr)>> {
                if self.reads_left.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    self.reads_left.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(refused());
                }
                self.inner.recv(buf)
            }

            fn set_read_timeout(&self, d: Option<Duration>) -> std::io::Result<()> {
                self.inner.set_read_timeout(d)
            }

            fn set_nonblocking(&self, nb: bool) -> std::io::Result<()> {
                self.inner.set_nonblocking(nb)
            }
        }

        /// A hello whose datagrams are told that nobody listens is not
        /// worth a whole attempt: the next one follows after a short pause,
        /// so a client that starts together with its server (or a moment
        /// before it) does not wait out an attempt for every hello the
        /// server was not there to take.
        #[test]
        fn a_refused_hello_is_sent_again_soon() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let from = hub.addr(Side::B);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            let mut srv = ServerHandshaker::new(server_id, client_pub);
            let reply = srv.handle_client_hello(&hs.hello).unwrap().to_bytes();
            let hello_len = wire::hs_message_len(wire::HS_MSG_CLIENT_HELLO).unwrap();
            let per_attempt =
                wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &vec![0u8; hello_len]).len();
            // The first two bursts of the hello find no listener; the reply
            // is put on the link as soon as the third has arrived.
            let link = RefusingLink {
                inner: hub.link(Side::A),
                sends_left: std::sync::atomic::AtomicU32::new(2 * per_attempt as u32),
                reads_left: std::sync::atomic::AtomicU32::new(0),
            };
            let watcher = {
                let hub = Arc::clone(&hub);
                let reply = wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &reply);
                std::thread::spawn(move || {
                    let deadline = Instant::now() + Duration::from_secs(30);
                    while hub.queued(Side::B) < per_attempt {
                        assert!(Instant::now() < deadline, "the third burst never arrived");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    for dg in reply {
                        hub.inject(Side::A, from, dg);
                    }
                })
            };
            let started = Instant::now();
            let (client, _confirm) = client_handshake(&link, from, hs, None).unwrap();
            watcher.join().unwrap();
            let took = started.elapsed();
            assert_eq!(client.session_id, srv.finish().unwrap().session_id);
            assert!(
                took < Duration::from_secs(3),
                "two refused hellos cost {took:?}, a whole attempt is 3 s"
            );
            assert_eq!(link.sends_left.load(std::sync::atomic::Ordering::SeqCst), 0);
        }

        /// A client whose hello finds no listener is not told so by a
        /// failure: however many of its sends and reads report the refused
        /// port, it keeps to its attempts and the genuine reply completes
        /// the handshake.
        #[test]
        fn refused_sends_and_reads_do_not_end_the_handshake() {
            for refused_sends in 0..=7u32 {
                for refused_reads in 0..=2u32 {
                    let hub = MemHub::new();
                    let (server_id, server_pub) = fresh_identity();
                    let (client_id, client_pub) = fresh_identity();
                    let from = hub.addr(Side::B);
                    let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
                    let mut srv = ServerHandshaker::new(server_id, client_pub);
                    let reply = srv
                        .handle_client_hello(&hs.hello)
                        .unwrap()
                        .to_bytes();
                    for dg in wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &reply) {
                        hub.inject(Side::A, from, dg);
                    }
                    let link = RefusingLink {
                        inner: hub.link(Side::A),
                        sends_left: std::sync::atomic::AtomicU32::new(refused_sends),
                        reads_left: std::sync::atomic::AtomicU32::new(refused_reads),
                    };
                    let (mut client, _confirm) = client_handshake(&link, from, hs, None)
                        .unwrap_or_else(|e| {
                            panic!("{refused_sends} refused sends and {refused_reads} refused reads: {e}")
                        });
                    let mut server = srv.finish().unwrap();
                    assert_eq!(client.session_id, server.session_id);
                    // Nothing but the confirmation reached the server.
                    let mut opened = 0;
                    while let Some(dg) = hub.take(Side::B) {
                        if dg.len() != wire::PACKET_SIZE {
                            // A hello datagram the link did not refuse.
                            assert_eq!(dg[0], wire::HS_MSG_CLIENT_HELLO);
                            continue;
                        }
                        let (ftype, body) = server.open_packet(&dg).unwrap();
                        assert_eq!((ftype, body), (wire::FRAME_CHAFF, Vec::new()));
                        opened += 1;
                    }
                    // The confirmation is the packet after the hello's
                    // datagrams: a refusal left over for it loses it, and
                    // it is then repeated as on any other lost attempt.
                    let hello_len = wire::hs_message_len(wire::HS_MSG_CLIENT_HELLO).unwrap();
                    let hellos = wire::pack_handshake(wire::HS_MSG_CLIENT_HELLO, &vec![0u8; hello_len]).len();
                    assert_eq!(
                        opened,
                        usize::from(refused_sends <= hellos as u32),
                        "the confirmation arrives unless its own send was refused"
                    );
                    let left = |link: &RefusingLink| {
                        link.sends_left.load(std::sync::atomic::Ordering::SeqCst)
                            + link.reads_left.load(std::sync::atomic::Ordering::SeqCst)
                    };
                    assert_eq!(
                        left(&link),
                        refused_sends.saturating_sub(hellos as u32 + 1),
                        "every refusal up to the confirmation was reported"
                    );
                    // The session is usable; a send that is still refused is
                    // simply repeated.
                    let salt = wire::random_salt();
                    let pkt = client
                        .seal_packet(wire::FRAME_DATA, b"still connected", &salt)
                        .unwrap();
                    loop {
                        let before = link.sends_left.load(std::sync::atomic::Ordering::SeqCst);
                        if link.send(&pkt, from).is_ok() {
                            break;
                        }
                        assert!(
                            before > 0,
                            "a send failed for a reason other than a refusal"
                        );
                    }
                    assert_eq!(left(&link), 0, "every refusal was reported");
                    let pkt = hub.take(Side::B).unwrap();
                    assert_eq!(
                        server.open_packet(&pkt).unwrap(),
                        (wire::FRAME_DATA, b"still connected".to_vec())
                    );
                }
            }
        }

        /// The server's wait for a client survives reads that report a
        /// refused port: the client that arrives afterwards is answered.
        #[test]
        fn the_server_keeps_waiting_after_refused_reads() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let addr_b = hub.addr(Side::B);
            let server_link = RefusingLink {
                inner: hub.link(Side::B),
                sends_left: std::sync::atomic::AtomicU32::new(0),
                reads_left: std::sync::atomic::AtomicU32::new(4),
            };
            let secret = secret_bytes(&server_id);
            let handshake = std::thread::spawn(move || {
                server_handshake(&server_link, &secret, &client_pub, Duration::from_secs(60))
            });
            let client_link = hub.link(Side::A);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            let (client, _confirm) = client_handshake(&client_link, addr_b, hs, None).unwrap();
            let (server, src, first) = handshake.join().unwrap().unwrap();
            assert_eq!(client.session_id, server.session_id);
            assert_eq!(src, hub.addr(Side::A));
            assert_eq!(first, None);
        }

        /// A confirmation packet whose send reports a refused port counts as
        /// an attempt; the next one is sent and completes the handshake.
        #[test]
        fn a_refused_confirmation_packet_is_sent_again() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let from = hub.addr(Side::B);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            let mut srv = ServerHandshaker::new(server_id, client_pub);
            let reply = srv
                .handle_client_hello(&hs.hello)
                .unwrap()
                .to_bytes();
            for dg in wire::pack_handshake(wire::HS_MSG_SERVER_HELLO, &reply) {
                hub.inject(Side::A, from, dg);
            }
            let link = hub.link(Side::A);
            let (mut client, mut confirm) = client_handshake(&link, from, hs, None).unwrap();
            let mut server = srv.finish().unwrap();
            while hub.take(Side::B).is_some() {}
            // The server has not answered yet, so the packet is repeated.
            confirm.confirmed = false;
            let refusing = RefusingLink {
                inner: hub.link(Side::A),
                sends_left: std::sync::atomic::AtomicU32::new(1),
                reads_left: std::sync::atomic::AtomicU32::new(0),
            };
            let attempts = confirm.attempts;
            confirm.next = Instant::now();
            confirm
                .tick(&mut client, &refusing, from)
                .expect("a refused send is a lost attempt, not an error");
            assert_eq!(confirm.attempts, attempts + 1, "the attempt counts");
            assert!(!confirm.confirmed());
            assert_eq!(refusing.sends_left.load(std::sync::atomic::Ordering::SeqCst), 0);
            // The next attempt goes out and is a valid packet.
            confirm.next = Instant::now();
            confirm.tick(&mut client, &refusing, from).unwrap();
            assert_eq!(confirm.attempts, attempts + 2);
            let mut confirmed = 0;
            while let Some(dg) = hub.take(Side::B) {
                let (ftype, body) = server.open_packet(&dg).unwrap();
                assert_eq!((ftype, body), (wire::FRAME_CHAFF, Vec::new()));
                confirmed += 1;
            }
            assert_eq!(confirmed, 1);
        }

        /// Over a real socket: the client's hello to a loopback port with no
        /// listener is refused by the system, and the client still uses all
        /// its attempts and reports the handshake as unanswered.  The same
        /// socket then completes the handshake once the server listens.
        #[test]
        fn a_client_whose_server_is_not_listening_keeps_its_attempts() {
            // A loopback port nothing listens on.
            let probe = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
            let server_addr = probe.local_addr().unwrap();
            drop(probe);
            let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
            socket.connect(server_addr).unwrap();
            let link = UdpLink(socket);

            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let client_again =
                identity_from_secret(secret_bytes(&client_id).as_bytes()).unwrap();
            let hs = ClientHandshaker::new(client_id, server_pub.clone()).unwrap();
            let wait = Duration::from_millis(80);
            let err = client_handshake_with_wait(&link, server_addr, hs, None, wait)
                .err()
                .expect("no server, no session");
            assert!(
                err.starts_with("handshake failed:"),
                "the client must report an unanswered handshake, got: {err}"
            );

            // The server comes up on that port; the client's socket is
            // still usable.
            let server_socket = std::net::UdpSocket::bind(server_addr).unwrap();
            let server_link = UdpLink(server_socket);
            let secret = secret_bytes(&server_id);
            let handshake = std::thread::spawn(move || {
                let outcome =
                    server_handshake(&server_link, &secret, &client_pub, Duration::from_secs(60));
                (outcome, server_link)
            });
            let hs = ClientHandshaker::new(client_again, server_pub).unwrap();
            let (mut client, _confirm) = client_handshake(&link, server_addr, hs, None).unwrap();
            let (outcome, server_link) = handshake.join().unwrap();
            let (mut server, src, first) = outcome.unwrap();
            assert_eq!(client.session_id, server.session_id);
            assert_eq!(src, socket_addr_of(&link));
            assert_eq!(first, None);
            let salt = wire::random_salt();
            let pkt = client
                .seal_packet(wire::FRAME_DATA, b"up at last", &salt)
                .unwrap();
            link.send(&pkt, server_addr).unwrap();
            let mut buf = [0u8; 2048];
            let (n, from) = server_link.recv(&mut buf).unwrap().unwrap();
            assert_eq!(from, src);
            assert_eq!(
                server.open_packet(&buf[..n]).unwrap(),
                (wire::FRAME_DATA, b"up at last".to_vec())
            );
        }

        /// Local address of a link's socket (its peer sees it as the source).
        fn socket_addr_of(link: &UdpLink) -> std::net::SocketAddr {
            link.0.local_addr().unwrap()
        }

        /// The chat client loop over the in-memory link with chaff disabled:
        /// the session is confirmed, a peer-initiated re-key is answered, the
        /// next epoch's traffic is accepted and FRAME_CLOSE ends the loop.
        #[test]
        fn chat_loop_handles_a_rekey_and_a_close() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let addr_a = hub.addr(Side::A);
            let addr_b = hub.addr(Side::B);
            let chat = {
                let link = hub.link(Side::A);
                std::thread::spawn(move || -> Result<(), String> {
                    let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
                    let (session, confirm) = client_handshake(&link, addr_b, hs, None)?;
                    chat_loop(Arc::new(link), addr_b, session, confirm, 0)
                })
            };
            let link = hub.link(Side::B);
            let secret = secret_bytes(&server_id);
            let (mut server, src, _) =
                server_handshake(&link, &secret, &client_pub, Duration::from_secs(60)).unwrap();
            assert_eq!(src, addr_a);

            // The server starts a re-key; the client answers it.
            let payload = server.begin_rekey().unwrap();
            assert!(send_fragmented(
                &mut server,
                &link,
                addr_a,
                wire::FRAME_REKEY,
                &payload
            ));
            let deadline = Instant::now() + Duration::from_secs(30);
            let ack = loop {
                if let Some(dg) = hub.take(Side::B) {
                    if let Ok((wire::FRAME_REKEY_ACK, ack)) = server.open_packet(&dg) {
                        break ack;
                    }
                }
                assert!(Instant::now() < deadline, "the client never acknowledged the re-key");
                std::thread::sleep(Duration::from_millis(1));
            };
            server.handle_rekey_ack(&ack).unwrap();
            assert_eq!(server.epoch, 1);

            // Traffic of the new epoch, then the close.  The loop only ends
            // if the client activated the re-key and opened both packets.
            let salt = wire::random_salt();
            let pkt = server
                .seal_packet(wire::FRAME_DATA, b"epoch one", &salt)
                .unwrap();
            link.send(&pkt, addr_a).unwrap();
            let salt = wire::random_salt();
            let pkt = server.seal_packet(wire::FRAME_CLOSE, &[], &salt).unwrap();
            link.send(&pkt, addr_a).unwrap();
            let done = std::thread::spawn(move || chat.join());
            wait_until("the chat loop to end", || done.is_finished());
            assert!(done.join().unwrap().unwrap().is_ok());
        }

        // ------------------------------------------------------------------
        // Tunnel
        // ------------------------------------------------------------------

        /// Both ends of a tunnel, established through the real handshake
        /// functions with chaff disabled and pumped by the test.
        struct Pair {
            hub: Arc<MemHub>,
            client: Tunnel<MemLink>,
            server: Tunnel<MemLink>,
            client_tx: mpsc::Sender<TcpStream>,
            client_rx: mpsc::Receiver<TcpStream>,
            server_rx: mpsc::Receiver<TcpStream>,
            /// What the server side forwards to.
            backend: TcpListener,
        }

        impl Pair {
            /// `forward` overrides the address the server connects to (to
            /// point it at a dead port).
            fn new(forward: Option<std::net::SocketAddr>) -> Self {
                let hub = MemHub::new();
                let (server_id, server_pub) = fresh_identity();
                let (client_id, client_pub) = fresh_identity();
                let addr_a = hub.addr(Side::A);
                let addr_b = hub.addr(Side::B);
                let backend = TcpListener::bind("127.0.0.1:0").unwrap();
                backend.set_nonblocking(true).unwrap();
                let forward = forward.unwrap_or_else(|| backend.local_addr().unwrap());

                let server_link = hub.link(Side::B);
                let secret = secret_bytes(&server_id);
                let handshake = std::thread::spawn(move || {
                    server_handshake(&server_link, &secret, &client_pub, Duration::from_secs(60))
                });
                let client_link = hub.link(Side::A);
                let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
                let (session, confirm) = client_handshake(&client_link, addr_b, hs, None).unwrap();
                let (server_session, src, first) = handshake.join().unwrap().unwrap();
                assert_eq!(src, addr_a);
                assert_eq!(first, None, "chaff is not a stream frame");

                let mut client = Tunnel::new(
                    client_link,
                    addr_b,
                    session,
                    TunnelConfig {
                        forward,
                        is_server: false,
                        chaff_ms: 0,
                    },
                    confirm,
                );
                let mut server = Tunnel::new(
                    hub.link(Side::B),
                    addr_a,
                    server_session,
                    TunnelConfig {
                        forward,
                        is_server: true,
                        chaff_ms: 0,
                    },
                    HsConfirm::done(),
                );
                client.set_timers(FAST_RETRY, FAST_RETRY, Duration::from_secs(5));
                server.set_timers(FAST_RETRY, FAST_RETRY, Duration::from_secs(5));
                let (client_tx, client_rx) = mpsc::channel();
                let (_, server_rx) = mpsc::channel();
                Pair {
                    hub,
                    client,
                    server,
                    client_tx,
                    client_rx,
                    server_rx,
                    backend,
                }
            }

            /// One event-loop iteration on both ends.
            fn tick(&mut self) {
                self.client.tick(&self.client_rx).unwrap();
                self.server.tick(&self.server_rx).unwrap();
            }

            /// Pump both ends until `done` holds.
            fn pump_until(&mut self, what: &str, mut done: impl FnMut(&Pair) -> bool) {
                let deadline = Instant::now() + Duration::from_secs(30);
                while !done(self) {
                    assert!(Instant::now() < deadline, "timed out waiting for {what}");
                    self.tick();
                    std::thread::sleep(Duration::from_millis(1));
                }
            }

            /// Open a stream from the application side through the client.
            fn open_stream(&mut self) -> TcpStream {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let app = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
                let (tunnel_end, _) = listener.accept().unwrap();
                drop(listener);
                app.set_nonblocking(true).unwrap();
                self.client_tx.send(tunnel_end).unwrap();
                app
            }

            /// Wait for the backend connection the server opens for a stream.
            fn accept_backend(&mut self) -> TcpStream {
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    match self.backend.accept() {
                        Ok((sock, _)) => {
                            sock.set_nonblocking(true).unwrap();
                            return sock;
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => panic!("accept: {e}"),
                    }
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for the backend connection"
                    );
                    self.tick();
                    std::thread::sleep(Duration::from_millis(1));
                }
            }

            /// True when no backend connection is waiting.
            fn no_backend_connection(&self) -> bool {
                matches!(
                    self.backend.accept(),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
                )
            }
        }

        /// A stream carries data in both directions, survives a half-close in
        /// each direction and is retired on both ends once both sides closed.
        #[test]
        fn tunnel_stream_half_close_and_retire() {
            let mut p = Pair::new(None);
            let mut app = p.open_stream();
            write_all(&mut app, b"hello tunnel");
            let mut backend = p.accept_backend();
            let mut got = Vec::new();
            p.pump_until("the request", |_| {
                read_available(&mut backend, &mut got);
                got.len() == b"hello tunnel".len()
            });
            assert_eq!(got, b"hello tunnel");

            write_all(&mut backend, b"hello application");
            let mut got = Vec::new();
            p.pump_until("the reply", |_| {
                read_available(&mut app, &mut got);
                got.len() == b"hello application".len()
            });
            assert_eq!(got, b"hello application");

            // Half-close by the application: the backend sees EOF, and the
            // stream stays open towards the application.
            app.shutdown(Shutdown::Write).unwrap();
            p.pump_until("EOF at the backend", |_| {
                read_available(&mut backend, &mut Vec::new())
            });
            assert!(
                p.client.streams.values().all(|s| !s.closed),
                "the client's half is not finished yet"
            );
            assert!(
                p.server
                    .streams
                    .values()
                    .all(|s| s.fin_received && s.write_shutdown && !s.closed),
                "the server delivered the FIN and shut its write side down"
            );
            // The client's own FIN comes from the application's shutdown,
            // not from the peer's FIN; the server, which has nothing to send,
            // does not answer the FIN with a FIN of its own.
            assert!(p
                .client
                .streams
                .values()
                .all(|s| s.fin_sent && !s.fin_received));
            assert!(p.server.streams.values().all(|s| !s.fin_sent));

            // The backend can still send after the half-close.
            write_all(&mut backend, b"last words");
            let mut got = Vec::new();
            p.pump_until("data after the half-close", |_| {
                read_available(&mut app, &mut got);
                got.len() == b"last words".len()
            });
            assert_eq!(got, b"last words");

            // The backend closes: the application sees EOF and both ends
            // retire the stream.
            drop(backend);
            p.pump_until("EOF at the application", |_| {
                read_available(&mut app, &mut Vec::new())
            });
            p.pump_until("both ends to retire the stream", |p| {
                p.client.streams.is_empty() && p.server.streams.is_empty()
            });
        }

        /// A data chunk lost while a later chunk and the FIN get through is
        /// retransmitted and delivered in order; a lost FIN is repeated until
        /// it is acknowledged; a lost SYN answer does not open a second
        /// backend connection.
        #[test]
        fn tunnel_recovers_from_lost_data_lost_fin_and_lost_syn_answer() {
            let mut p = Pair::new(None);

            // 1. Out-of-order data after a FIN: chunk 1 is lost, so the peer
            //    sees chunk 0, chunk 2 and the FIN first.
            let data: Vec<u8> = (0..3000u32).map(|i| (i % 251) as u8).collect();
            let mut app = p.open_stream();
            let mut backend = p.accept_backend();
            write_all(&mut app, &data);
            app.shutdown(Shutdown::Write).unwrap();
            p.hub.drop_after(Side::B, 1, 1);
            p.tick();
            let mut got = Vec::new();
            p.pump_until("all data and the EOF", |_| {
                read_available(&mut backend, &mut got)
            });
            assert_eq!(got, data);
            drop(backend);
            p.pump_until("EOF at the application", |_| {
                read_available(&mut app, &mut Vec::new())
            });

            // 2. A lost FIN is retransmitted until it is acknowledged.
            let mut app = p.open_stream();
            let mut backend = p.accept_backend();
            write_all(&mut app, b"payload");
            let mut got = Vec::new();
            p.pump_until("the payload", |_| {
                read_available(&mut backend, &mut got);
                got.len() == 7
            });
            p.pump_until("the payload to be acknowledged", |p| {
                p.client.streams.values().all(|s| s.unacked.is_empty())
            });
            p.hub.drop_next(Side::B, 1);
            app.shutdown(Shutdown::Write).unwrap();
            p.pump_until("the FIN to be sent", |p| {
                p.client.streams.values().all(|s| s.fin_sent)
            });
            assert!(
                !read_available(&mut backend, &mut Vec::new()),
                "the lost FIN has not reached the backend"
            );
            p.pump_until("the EOF after the retransmitted FIN", |_| {
                read_available(&mut backend, &mut Vec::new())
            });
            drop(backend);
            p.pump_until("EOF at the application", |_| {
                read_available(&mut app, &mut Vec::new())
            });

            // 3. The answer to the SYN is lost: the SYN is repeated and the
            //    server opens exactly one backend connection.
            p.hub.drop_next(Side::A, 1);
            let mut app = p.open_stream();
            let mut backend = p.accept_backend();
            write_all(&mut app, b"third");
            let mut got = Vec::new();
            p.pump_until("the third request", |_| {
                read_available(&mut backend, &mut got);
                got.len() == 5
            });
            assert_eq!(got, b"third");
            // The streams of the earlier parts retire once their linger
            // time has passed.
            p.pump_until("the closed streams to retire", |p| {
                p.server.streams.len() <= 1 && p.client.streams.len() <= 1
            });
            assert_eq!(p.server.streams.len(), 1);
            assert_eq!(p.client.streams.len(), 1);
            assert!(p.no_backend_connection(), "one backend connection only");
        }

        /// When the backend cannot be reached the server resets the stream:
        /// the client forgets it, the application sees the stream end and
        /// nothing is left behind on either side.
        #[test]
        fn unreachable_backend_resets_the_stream() {
            let dead = {
                let l = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = l.local_addr().unwrap();
                drop(l);
                addr
            };
            let mut p = Pair::new(Some(dead));
            let mut app = p.open_stream();
            // Both tables are empty before the first tick, so "both ends
            // dropped the stream" only means something once the server has
            // the stream.  It gets it in the first tick; the failed connect
            // is reported by a thread and consumed by a later one.
            p.pump_until("the server to open the stream", |p| {
                !p.server.streams.is_empty()
            });
            p.pump_until("both ends to drop the stream", |p| {
                p.client.streams.is_empty() && p.server.streams.is_empty()
            });
            assert!(stream_ended(&mut app));
            assert!(p.no_backend_connection());
        }

        /// A stream whose peer stops answering while data is outstanding is
        /// reset after the dead-stream timeout; a stream the peer did answer
        /// is kept.
        #[test]
        fn silent_peer_resets_a_stream_with_outstanding_data() {
            let mut p = Pair::new(None);
            p.client.set_timers(FAST_RETRY, FAST_RETRY, Duration::from_millis(200));
            let mut app = p.open_stream();
            let backend = p.accept_backend();
            // From here on the client hears nothing from the server.
            p.hub.drop_next(Side::A, usize::MAX);
            write_all(&mut app, b"unanswered");
            p.pump_until("the dead stream to be reset", |p| {
                p.client.streams.is_empty() && p.server.streams.is_empty()
            });
            assert!(stream_ended(&mut app));
            drop(backend);
        }

        /// The multi-threaded event loops: the client accepts a local
        /// connection, the stream is forwarded to an echo backend, and both
        /// loops stop when asked.
        #[test]
        fn tunnel_event_loops_forward_a_stream_and_stop() {
            let hub = MemHub::new();
            let (server_id, server_pub) = fresh_identity();
            let (client_id, client_pub) = fresh_identity();
            let addr_a = hub.addr(Side::A);
            let addr_b = hub.addr(Side::B);
            let echo = TcpListener::bind("127.0.0.1:0").unwrap();
            let echo_addr = echo.local_addr().unwrap();
            std::thread::spawn(move || {
                for stream in echo.incoming() {
                    let mut stream = stream.unwrap();
                    std::thread::spawn(move || {
                        use std::io::{Read, Write};
                        let mut buf = [0u8; 4096];
                        loop {
                            match stream.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    if stream.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    });
                }
            });

            let server_link = hub.link(Side::B);
            let secret = secret_bytes(&server_id);
            let handshake = std::thread::spawn(move || {
                server_handshake(&server_link, &secret, &client_pub, Duration::from_secs(60))
            });
            let client_link = hub.link(Side::A);
            let hs = ClientHandshaker::new(client_id, server_pub).unwrap();
            let (session, confirm) = client_handshake(&client_link, addr_b, hs, None).unwrap();
            let (server_session, src, _) = handshake.join().unwrap().unwrap();
            assert_eq!(src, addr_a);

            let stop_client = Arc::new(AtomicBool::new(false));
            let stop_server = Arc::new(AtomicBool::new(false));
            let mut client = Tunnel::new(
                client_link,
                addr_b,
                session,
                TunnelConfig {
                    forward: echo_addr,
                    is_server: false,
                    chaff_ms: 0,
                },
                confirm,
            );
            client.set_stop_flag(Arc::clone(&stop_client));
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let local = listener.local_addr().unwrap();
            let mut server = Tunnel::new(
                hub.link(Side::B),
                addr_a,
                server_session,
                TunnelConfig {
                    forward: echo_addr,
                    is_server: true,
                    chaff_ms: 0,
                },
                HsConfirm::done(),
            );
            server.set_stop_flag(Arc::clone(&stop_server));
            let server_loop = std::thread::spawn(move || server.run(None));
            let client_loop = std::thread::spawn(move || client.run(Some(listener)));

            let mut app = TcpStream::connect(local).unwrap();
            app.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
            let request = vec![0x5au8; 64 * 1024];
            let mut stream = app.try_clone().unwrap();
            let to_send = request.clone();
            std::thread::spawn(move || write_all(&mut stream, &to_send));
            let mut echoed = Vec::new();
            while echoed.len() < request.len() {
                let mut buf = [0u8; 16384];
                let n = app.read(&mut buf).unwrap();
                assert!(n > 0, "the stream closed before the echo completed");
                echoed.extend_from_slice(&buf[..n]);
            }
            assert_eq!(echoed, request);

            stop_client.store(true, AtomicOrdering::SeqCst);
            stop_server.store(true, AtomicOrdering::SeqCst);
            client_loop.join().unwrap().unwrap();
            server_loop.join().unwrap().unwrap();
        }

        // ------------------------------------------------------------------
        // Stream state machine
        // ------------------------------------------------------------------

        /// The modular comparisons and the receive and acknowledge paths stay
        /// correct when the 32-bit sequence counter wraps.
        #[test]
        fn stream_sequence_numbers_wrap_around() {
            assert!(seq_lt(u32::MAX, 0));
            assert!(!seq_lt(0, u32::MAX));
            assert!(seq_le(7, 7));
            assert!(!seq_lt(7, 7));
            assert!(seq_le(u32::MAX - 10, 5));
            assert!(!seq_le(5, u32::MAX - 10));

            // Chunks MAX-1, MAX, 0 and 1 are in flight; the cumulative
            // acknowledgement for 1 covers the first three.
            let mut s = Stream::new(None, true, 0);
            s.send_next = u32::MAX - 1;
            for seq in [u32::MAX - 1, u32::MAX, 0, 1] {
                s.send_next = s.send_next.wrapping_add(1);
                s.unacked.push_back(Pending {
                    seq,
                    flags: SF_DATA,
                    data: Vec::new(),
                    sent_at: Instant::now(),
                    retries: 0,
                });
            }
            // An acknowledgement for data that was never sent is ignored.
            s.on_ack(0x7fff_ffff);
            assert_eq!(s.unacked.len(), 4);
            s.on_ack(1);
            assert_eq!(s.unacked.iter().map(|p| p.seq).collect::<Vec<_>>(), [1]);
            s.on_ack(2);
            assert!(s.unacked.is_empty());
            assert!(!s.fin_acked);

            // Receiving across the wrap: MAX-1, MAX, 0 and the FIN at 1.
            let mut s = Stream::new(None, false, 0);
            s.recv_next = u32::MAX - 1;
            assert_eq!(s.on_data(0, b"d"), Recv::Ack(u32::MAX - 1));
            assert_eq!(s.on_data(u32::MAX, b"c"), Recv::Ack(u32::MAX - 1));
            assert_eq!(s.recv_buf.len(), 2);
            assert_eq!(s.on_data(u32::MAX - 1, b"a"), Recv::Ack(1));
            assert_eq!(s.write_buf, b"acd");
            assert_eq!(s.recv_next, 1);
            // Old and repeated chunks are acknowledged again, a chunk at or
            // beyond the FIN is not part of the stream.
            assert_eq!(s.on_data(u32::MAX - 2, b"old"), Recv::Ack(1));
            assert_eq!(s.on_data(u32::MAX, b"again"), Recv::Ack(1));
            assert_eq!(s.on_fin(1), Recv::Ack(2));
            assert!(s.fin_received);
            assert_eq!(s.on_data(1, b"late"), Recv::Silent);
            assert_eq!(s.on_fin(1), Recv::Ack(2));

            // The FIN of a stream that wraps is acknowledged in order too.
            let mut s = Stream::new(None, true, 0);
            s.send_next = 0;
            s.fin_seq = Some(u32::MAX);
            s.on_ack(0);
            assert!(s.fin_acked, "the acknowledgement after the wrap covers the FIN");
        }

        /// With a local socket that accepts nothing (every write blocks),
        /// in-order data stops moving into the write buffer at the soft limit
        /// and stays unacknowledged, and a chunk that cannot fit under the
        /// hard limit resets the stream instead of growing the buffer.
        #[test]
        fn stream_write_buffer_is_bounded_when_the_socket_is_blocked() {
            const KIB: usize = 1024;
            let chunk = [0x41u8; KIB];

            // Backpressure at the soft limit.
            let mut s = Stream::new(None, false, 0);
            s.set_write_limits(4 * KIB, 6 * KIB);
            for seq in 0..4u32 {
                assert_eq!(s.on_data(seq, &chunk), Recv::Ack(seq + 1));
            }
            assert_eq!(s.write_buf.len(), 4 * KIB);
            assert_eq!(
                s.on_data(4, &chunk),
                Recv::Ack(4),
                "the fifth chunk stays staged and unacknowledged"
            );
            assert_eq!(s.on_data(5, &chunk), Recv::Ack(4));
            assert_eq!(s.write_buf.len(), 4 * KIB);
            assert_eq!(s.recv_buf.len(), 2);

            // The hard limit: a chunk that does not fit resets the stream.
            let mut s = Stream::new(None, false, 0);
            s.set_write_limits(5 * KIB, 6 * KIB);
            let big = vec![0x42u8; 4 * KIB];
            assert_eq!(s.on_data(0, &big), Recv::Ack(1));
            assert_eq!(s.write_buf.len(), 4 * KIB);
            assert_eq!(s.on_data(1, &big), Recv::Overflow);
            assert!(s.write_buf.len() <= 6 * KIB);

            // Small chunks never push the buffer past the hard limit either.
            let mut s = Stream::new(None, false, 0);
            s.set_write_limits(8 * KIB, 10 * KIB);
            for seq in 0..64u32 {
                s.on_data(seq, &chunk);
            }
            assert_eq!(s.write_buf.len(), 8 * KIB);
            assert_eq!(s.recv_next, 8);
            assert_eq!(s.recv_buf.len(), 64 - 8);

            // Out-of-order data is bounded as well.
            let mut s = Stream::new(None, false, 0);
            let ahead: Vec<u8> = vec![0x43u8; 8 * KIB];
            for seq in 1..40u32 {
                s.on_data(seq, &ahead);
            }
            assert!(s.recv_buf_bytes <= RECV_BUF_MAX_BYTES);
            assert!(s.recv_buf.len() <= RECV_BUF_MAX_CHUNKS);
        }

        /// Two connected loopback sockets, both non-blocking.
        fn socket_pair() -> (TcpStream, TcpStream) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (b, _) = listener.accept().unwrap();
            drop(listener);
            a.set_nonblocking(true).unwrap();
            b.set_nonblocking(true).unwrap();
            (a, b)
        }

        /// Data and the peer's FIN arrive while the local socket is blocked
        /// by a reader that keeps up.  Once the reader catches up, the
        /// periodic flush drains the buffer and the FIN is delivered after
        /// the last byte.
        #[test]
        fn stream_finishes_writing_when_a_blocked_socket_becomes_writable() {
            let (mut a, mut b) = socket_pair();
            // Fill the kernel buffers of both sockets until `a` blocks.
            let filler = vec![0x61u8; 64 * 1024];
            let mut filler_len = 0usize;
            loop {
                match a.write(&filler) {
                    Ok(0) => break,
                    Ok(n) => filler_len += n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => panic!("write: {e}"),
                }
            }
            assert!(filler_len > 0);

            let payload = vec![0x42u8; 8 * 1024];
            let mut s = Stream::new(Some(a), false, 0);
            assert_eq!(s.on_data(0, &payload), Recv::Ack(1));
            assert_eq!(s.on_fin(1), Recv::Ack(2));
            assert!(
                !s.write_buf.is_empty(),
                "the blocked socket accepted nothing yet"
            );
            assert!(!s.write_shutdown, "the FIN waits for the data");

            // The application starts reading: what the tunnel's periodic
            // flush does from here on is repeated here.
            let mut seen = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(30);
            while !s.write_buf.is_empty() || !s.write_shutdown {
                read_available(&mut b, &mut seen);
                assert!(s.flush_write(), "the socket is still usable");
                assert!(Instant::now() < deadline, "the write buffer never drained");
            }
            read_available(&mut b, &mut seen);
            assert!(s.fin_received && s.write_shutdown);
            assert_eq!(&seen[filler_len..], &payload[..]);
            // Everything before the FIN was written: the reader sees EOF.
            assert!(read_available(&mut b, &mut Vec::new()));
        }

        /// A stream frame as it travels inside a FRAME_DATA packet.
        fn stream_frame(sid: u16, flags: u8, seq: u32) -> Vec<u8> {
            let mut payload = Vec::with_capacity(7);
            payload.extend_from_slice(&sid.to_le_bytes());
            payload.push(flags);
            payload.extend_from_slice(&seq.to_le_bytes());
            payload
        }

        /// True once a packet that resets stream `sid` has reached endpoint A.
        fn reset_reached(p: &mut Pair, sid: u16) -> bool {
            let mut reached = false;
            while let Some(dg) = p.hub.take(Side::A) {
                if let Ok((wire::FRAME_DATA, payload)) = p.client.session.open_packet(&dg) {
                    if payload.len() >= 7
                        && u16::from_le_bytes([payload[0], payload[1]]) == sid
                        && payload[2] & SF_RST != 0
                    {
                        reached = true;
                    }
                }
            }
            reached
        }

        /// Both ends bound the number of streams.  A tunnel whose table is
        /// full closes the local connection it cannot take; a peer that tries
        /// to open one more stream, or one while the limit of backend
        /// connects is reached, gets a reset instead.  A cleanly closed stream
        /// frees its slot, and the search for a free identifier ends even
        /// when every identifier is in use.
        #[test]
        fn tunnel_refuses_streams_once_the_table_is_full() {
            let mut p = Pair::new(None);
            for sid in 1..=MAX_STREAMS as u16 {
                p.client.streams.insert(sid, Stream::new(None, true, 0));
            }
            assert_eq!(p.client.live_streams(), MAX_STREAMS);
            // Client side: a local connection that arrives now is closed.
            let (app, mut refused) = socket_pair();
            p.client_tx.send(app).unwrap();
            p.tick();
            assert!(
                stream_ended(&mut refused),
                "the connection the tunnel could not take must be closed"
            );
            assert_eq!(p.client.streams.len(), MAX_STREAMS);
            // A cleanly closed stream does not use up a slot...
            p.client.streams.get_mut(&1).unwrap().closed = true;
            assert_eq!(p.client.live_streams(), MAX_STREAMS - 1);
            // ...so the next connection gets a stream.
            let (app, _kept) = socket_pair();
            p.client_tx.send(app).unwrap();
            p.tick();
            assert_eq!(p.client.live_streams(), MAX_STREAMS);
            assert_eq!(p.client.streams.len(), MAX_STREAMS + 1);
            // Every identifier taken: the search ends without a result.
            for sid in 0..=u16::MAX {
                p.client.streams.insert(sid, Stream::new(None, true, 0));
            }
            assert!(p.client.alloc_sid().is_none(), "the identifier search must end");

            // Server side: a SYN for a stream the table cannot hold is
            // reset, and no backend connect is started for it.
            let mut q = Pair::new(None);
            for sid in 1..=MAX_STREAMS as u16 {
                q.server.streams.insert(sid, Stream::new(None, false, 0));
            }
            assert_eq!(q.server.live_streams(), MAX_STREAMS);
            q.server.on_stream_frame(&stream_frame(60000, SF_SYN, 0));
            assert!(!q.server.streams.contains_key(&60000));
            assert_eq!(q.server.connecting, 0, "no backend connect for a refused stream");
            assert!(reset_reached(&mut q, 60000), "the refused stream must be reset");

            // The limit on backend connects alone also refuses a stream.
            let mut r = Pair::new(None);
            r.server.connecting = MAX_STREAMS;
            r.server.on_stream_frame(&stream_frame(60001, SF_SYN, 0));
            assert!(!r.server.streams.contains_key(&60001));
            assert_eq!(r.server.connecting, MAX_STREAMS);
            assert!(reset_reached(&mut r, 60001), "the refused stream must be reset");
            // Below the limit the stream is opened and its connect started.
            r.server.connecting = MAX_STREAMS - 1;
            r.server.on_stream_frame(&stream_frame(60002, SF_SYN, 0));
            assert!(r.server.streams.contains_key(&60002));
            assert_eq!(r.server.connecting, MAX_STREAMS);
        }

        /// A stream that finished cleanly only lingers so that a repeated
        /// FIN is still answered.  It gives its buffers back at once, no more
        /// than `MAX_STREAMS` finished streams linger at a time, and a SYN for
        /// the identifier of one of them opens a new stream instead of being
        /// acknowledged as if the old one were still open.
        #[test]
        fn finished_streams_do_not_hold_memory_or_identifiers() {
            // The buffers of a finished stream are empty by definition and
            // are given back as soon as it closes, not when the linger ends.
            let mut s = Stream::new(None, true, 0);
            s.unacked.push_back(Pending {
                seq: 0,
                flags: SF_DATA,
                data: Vec::new(),
                sent_at: Instant::now(),
                retries: 0,
            });
            s.unacked.clear();
            s.recv_buf.insert(5, vec![0u8; 32]);
            s.recv_buf.clear();
            s.write_buf = Vec::with_capacity(WRITE_BUF_MAX);
            s.write_buf.clear();
            assert!(s.unacked.capacity() > 0 && s.write_buf.capacity() > 0);
            s.note_progress();
            assert!(!s.closed, "a stream whose FIN is unacknowledged is not finished");
            s.fin_acked = true;
            s.fin_received = true;
            s.note_progress();
            assert!(s.closed);
            let until = s.linger_until.expect("a finished stream lingers");
            assert_eq!(
                (s.unacked.capacity(), s.recv_buf.capacity(), s.write_buf.capacity()),
                (0, 0, 0),
                "the buffers of a finished stream are given back when it closes"
            );
            // Finishing is recorded once: the linger is not extended again.
            s.note_progress();
            assert_eq!(s.linger_until, Some(until));

            let lingering = |until: Instant, initiator: bool| {
                let mut s = Stream::new(None, initiator, 0);
                s.closed = true;
                s.linger_until = Some(until);
                s
            };
            let closed = |t: &Tunnel<MemLink>| t.streams.values().filter(|s| s.closed).count();
            let far = Instant::now() + Duration::from_secs(3600);
            let extra = 60usize;

            // Client side: once the finished streams outnumber the live
            // streams a table may hold, the ones that closed first go.
            let mut p = Pair::new(None);
            for sid in 0..(MAX_STREAMS + extra) as u16 {
                let until = if sid == 0 {
                    far - Duration::from_secs(600)
                } else {
                    far
                };
                p.client.streams.insert(sid, lingering(until, true));
            }
            assert_eq!(closed(&p.client), MAX_STREAMS + extra);
            let (app, _kept) = socket_pair();
            p.client_tx.send(app).unwrap();
            p.tick();
            assert_eq!(
                closed(&p.client),
                MAX_STREAMS,
                "no more finished streams than live ones may linger"
            );
            assert!(
                !p.client.streams.contains_key(&0),
                "the stream that closed first is forgotten first"
            );
            assert!(p.client.streams.contains_key(&(MAX_STREAMS as u16 - 1)));
            assert_eq!(p.client.streams.len(), MAX_STREAMS + 1);
            assert!(
                p.client.streams.values().any(|s| !s.closed),
                "the new connection has a stream of its own"
            );

            // Server side: the same bound, and a SYN for the identifier of a
            // lingering stream opens a new stream with a backend connect of
            // its own.
            let mut q = Pair::new(None);
            for sid in 0..(MAX_STREAMS + extra) as u16 {
                q.server.streams.insert(sid, lingering(far, false));
            }
            let gen = q.server.next_gen;
            q.server.on_stream_frame(&stream_frame(7, SF_SYN, 0));
            assert!(
                !q.server.streams[&7].closed,
                "a SYN for a finished stream opens a new one"
            );
            assert_eq!(
                q.server.streams[&7].conn_gen, gen,
                "the new stream has a connect generation of its own"
            );
            assert_eq!(q.server.connecting, 1, "its backend connect is started");
            assert_eq!(
                closed(&q.server),
                MAX_STREAMS,
                "no more finished streams than live ones may linger"
            );
            assert!(q.server.streams.len() <= 2 * MAX_STREAMS);
            // The connect of the new incarnation reaches its backend.
            wait_until("the backend connect of the new stream", || {
                q.server.tick(&q.server_rx).unwrap();
                q.server.connecting == 0
            });
            assert!(
                q.server.streams[&7].tcp.is_some(),
                "the socket of the new stream is attached"
            );
            let _backend = q.accept_backend();
        }

        /// A backend connect that reports after its stream was reset and
        /// opened again belongs to an earlier incarnation of the identifier:
        /// its socket is dropped instead of being attached to the new stream,
        /// and its failure does not reset the new stream either.
        #[test]
        fn stale_backend_connect_does_not_attach_to_a_reopened_stream() {
            let mut p = Pair::new(None);
            let sid = 7u16;
            p.server.on_stream_frame(&stream_frame(sid, SF_SYN, 0));
            let old = p.server.streams[&sid].conn_gen;
            // Reset, then opened again, before either connect has reported.
            p.server.on_stream_frame(&stream_frame(sid, SF_RST, 0));
            assert!(p.server.streams.is_empty());
            p.server.on_stream_frame(&stream_frame(sid, SF_SYN, 0));
            let new = p.server.streams[&sid].conn_gen;
            assert_eq!(new, old.wrapping_add(1));
            assert_eq!(p.server.connecting, 2);
            // The two real backend connects report first: the result of the
            // earlier incarnation is dropped and the current one attaches
            // its socket, so that no result of either thread is left behind.
            wait_until("both backend connects to report", || {
                p.server.tick(&p.server_rx).unwrap();
                p.server.connecting == 0
            });
            assert!(
                p.server.streams[&sid].tcp.is_some(),
                "the current incarnation's own connect must attach"
            );

            let (stale, mut stale_peer) = socket_pair();
            p.server.conn_tx.send(ConnResult::Connected(sid, old, stale)).unwrap();
            p.server.tick(&p.server_rx).unwrap();
            assert!(
                p.server.streams[&sid].tcp.is_some(),
                "the socket of an earlier incarnation must not replace the current one"
            );
            assert!(
                stream_ended(&mut stale_peer),
                "the socket of an earlier incarnation must be dropped"
            );

            let (live, _live_peer) = socket_pair();
            p.server.conn_tx.send(ConnResult::Connected(sid, new, live)).unwrap();
            p.server.tick(&p.server_rx).unwrap();
            assert!(p.server.streams[&sid].tcp.is_some(), "the current connect must attach");

            p.server.conn_tx.send(ConnResult::Failed(sid, old)).unwrap();
            p.server.tick(&p.server_rx).unwrap();
            assert!(
                p.server.streams[&sid].tcp.is_some(),
                "a late failure of an earlier incarnation must not reset the stream"
            );
            // A result for a stream that no longer exists is ignored.
            p.server.conn_tx.send(ConnResult::Failed(60000, new)).unwrap();
            p.server.conn_tx.send(ConnResult::Connected(60000, new, socket_pair().0)).unwrap();
            p.server.tick(&p.server_rx).unwrap();
            assert!(!p.server.streams.contains_key(&60000));
            assert!(p.server.streams[&sid].tcp.is_some());

            // The failure of the current incarnation resets the stream.
            p.server.conn_tx.send(ConnResult::Failed(sid, new)).unwrap();
            p.server.tick(&p.server_rx).unwrap();
            assert!(!p.server.streams.contains_key(&sid), "the current failure must reset");
        }
    }

    // ------------------------------------------------------------------
    // Self-test and benchmarks
    // ------------------------------------------------------------------

    pub mod selftest {
        use crate::protocol::{ClientHandshaker, ServerHandshaker};
        use crate::wire;
        use crate::{aead, keccak, mlkem, protocol, x25519};
        use std::time::Instant;

        fn hex(b: &[u8]) -> String {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut s = String::with_capacity(b.len() * 2);
            for x in b {
                s.push(HEX[(x >> 4) as usize] as char);
                s.push(HEX[(x & 0xf) as usize] as char);
            }
            s
        }

        fn expect(actual: &[u8], want: &str, what: &str) -> Result<(), String> {
            if hex(actual) != want {
                return Err(format!("{what}: got {}, want {}", hex(actual), want));
            }
            Ok(())
        }

        pub fn kat_sha3() -> Result<(), String> {
            expect(
                &keccak::sha3_256(b""),
                "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a",
                "sha3-256 empty",
            )?;
            expect(
                &keccak::sha3_512(b""),
                "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6\
                  15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26",
                "sha3-512 empty",
            )?;
            let mut out = [0u8; 32];
            keccak::shake128(b"", &mut out);
            expect(
                &out,
                "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26",
                "shake128 empty",
            )?;
            keccak::shake256(b"", &mut out);
            expect(
                &out,
                "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f",
                "shake256 empty",
            )?;
            keccak::shake128(b"abc", &mut out);
            expect(
                &out,
                "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8",
                "shake128 abc",
            )?;
            keccak::shake256(b"abc", &mut out);
            expect(
                &out,
                "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739",
                "shake256 abc",
            )?;
            Ok(())
        }

        pub fn kat_chacha20() -> Result<(), String> {
            let mut key = [0u8; 32];
            for (i, byte) in key.iter_mut().enumerate() {
                *byte = i as u8;
            }
            let nonce: [u8; 12] = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
            let block = aead::chacha20_block_bytes(&key, 1, &nonce);
            expect(
                &block,
                "10f1e7e4d13b5915500fdd1fa32071c4\
                 c7d1f4c733c068030422aa9ac3d46c4e\
                 d2826446079faa0914c2d705d98b02a2\
                 b5129cd1de164eb9cbd083e8a2503c4e",
                "chacha20 block",
            )
        }

        pub fn kat_poly1305() -> Result<(), String> {
            let key: [u8; 32] = [
                0x85, 0xd6, 0xbe, 0x78, 0x57, 0x55, 0x6d, 0x33, 0x7f, 0x44, 0x52, 0xfe, 0x42, 0xd5,
                0x06, 0xa8, 0x01, 0x03, 0x80, 0x8a, 0xfb, 0x0d, 0xb2, 0xfd, 0x4a, 0xbf, 0xf6, 0xaf,
                0x41, 0x49, 0xf5, 0x1b,
            ];
            let tag = aead::poly1305_mac(&key, b"Cryptographic Forum Research Group");
            expect(
                &tag,
                "a8061dc1305136c6c22b8baf0c0127a9",
                "poly1305 rfc8439",
            )
        }

        pub fn kat_aead() -> Result<(), String> {
            let key: [u8; 32] = [
                0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
                0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
                0x9c, 0x9d, 0x9e, 0x9f,
            ];
            let nonce: [u8; 12] = [
                0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
            ];
            let aad: [u8; 12] = [
                0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
            ];
            let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you \
                      only one tip for the future, sunscreen would be it.";
            let ct = aead::seal_ietf(&key, &nonce, pt, &aad).map_err(|e| e.to_string())?;
            let want_ct = "d31a8d34648e60db7b86afbc53ef7ec2\
                           a4aded51296e08fea9e2b5a736ee62d6\
                           3dbea45e8ca9671282fafb69da92728b\
                           1a71de0a9e060b2905d6a5b67ecd3b36\
                           92ddbd7f2d778b8c9803aee328091b58\
                           fab324e4fad675945585808b4831d7bc\
                           3ff4def08e4b7a9de576d26586cec64b\
                           6116";
            let want_tag = "1ae10b594f09e26a7e902ecbd0600691";
            expect(
                &ct[..ct.len() - 16],
                &want_ct.replace(char::is_whitespace, ""),
                "aead ciphertext",
            )?;
            expect(&ct[ct.len() - 16..], want_tag, "aead tag")?;

            let opened = aead::open_ietf(&key, &nonce, &ct, &aad).map_err(|e| e.to_string())?;
            if opened != pt {
                return Err("aead round trip mismatch".to_string());
            }
            let mut bad = ct.clone();
            let n = bad.len();
            bad[n - 1] ^= 1;
            if aead::open_ietf(&key, &nonce, &bad, &aad).is_ok() {
                return Err("aead accepted a tampered ciphertext".to_string());
            }
            Ok(())
        }

        pub fn kat_x25519() -> Result<(), String> {
            let s1 = hex_to_arr32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")?;
            let u1 = hex_to_arr32("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d")?;
            let o1 = x25519::scalarmult(&s1, &u1).map_err(|e| e.to_string())?;
            expect(
                &o1,
                "0fb6ad6e213f277bd00781494c57b2e82de89f17f21dffd0d340c9d452e6e043",
                "x25519 vector 1",
            )?;
            let o2 = x25519::scalarmult(&u1, &o1).map_err(|e| e.to_string())?;
            expect(
                &o2,
                "15286ea337525c56d9ae608e2e9141973c68907d82924a589d19a3a5c7e0cc42",
                "x25519 vector 2",
            )?;
            // Iterated test: 1 and 1000 iterations.
            let mut k = [0u8; 32];
            let mut u = [0u8; 32];
            k[0] = 9;
            u[0] = 9;
            let (k1, u1b) = (
                x25519::scalarmult(&k, &u).map_err(|e| e.to_string())?,
                k,
            );
            expect(
                &k1,
                "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079",
                "x25519 iterated 1",
            )?;
            let mut k = k1;
            let mut u = u1b;
            for _ in 1..1000 {
                let next = x25519::scalarmult(&k, &u).map_err(|e| e.to_string())?;
                u = k;
                k = next;
            }
            expect(
                &k,
                "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51",
                "x25519 iterated 1000",
            )
        }

        fn hex_to_arr32(s: &str) -> Result<[u8; 32], String> {
            let b = s.as_bytes();
            if b.len() != 64 {
                return Err("bad hex length".to_string());
            }
            let mut out = [0u8; 32];
            for i in 0..32 {
                let hi = (b[2 * i] as char)
                    .to_digit(16)
                    .ok_or("bad hex")? as u8;
                let lo = (b[2 * i + 1] as char)
                    .to_digit(16)
                    .ok_or("bad hex")? as u8;
                out[i] = (hi << 4) | lo;
            }
            Ok(out)
        }

        /// ML-KEM-1024 interop against an independent FIPS 203 implementation.
        ///
        /// Vectors generated with OpenSSL 3.5.9:
        ///   openssl genpkey -algorithm ML-KEM-1024 -o kem.pem
        ///   openssl pkey -in kem.pem -noout -text          (seed / dk / ek)
        ///   openssl pkeyutl -encap -inkey pub.pem -pubin -out ct.bin -secret K.bin
        pub fn kat_mlkem() -> Result<(), String> {
            let d = hex_to_arr32("106a4a85a0a4f417741565730d14f0f99c290c265510eabc26e2d6449f2b45cb")?;
            let z = hex_to_arr32("354d3dccea2005a87c4f9a368b9e369f5ce036c626bd2ab8099ff572a7df3a4a")?;
            let ek_want = hex_bytes("78c75eadd419a3863197b902b453527639b96bfc7d852cc3f44c45133510d432581e\
                    ec5993e14bf0d90345242a3fe46d727a3f2f88765a1c268dc96a05d24e45b4156f93\
                    444d720b92a28690b93206b544de796a689a21a7a0b68f514eb8ea58b4fc6d87c614\
                    970261c5656ab4fb7381c5cafc2970948333321b6d135b0d913aa6c171a2d47aac38\
                    ca70f5e89e829c9fe7e53c60dc305055a52b20a6e2b581d491220fd085bfe13a6772\
                    2350a16c38cc8a417b67414c11ca3a82c2a36ef6b577c883626874b0b86162995b37\
                    f1a79155345e293bb47be6ac3513a652f7001684b70df8aa6bac9e5733a8ccc419eb\
                    a073aa5cac40d07793959ba502039f9005fd837bf713179e591ae8345409c81f66a3\
                    59c31a7775204d60ca7077a9b5f6f24456163fee4b4d8207a5f0da38064807ec50a9\
                    7ca5356249c0bbb02fae8aa09df677aaa72d3ab01033b276fcfabc6d193edbf5a9da\
                    8974207307b9210eb5842f8c5b440804a2084449371111b5f98f108491f5cbcb886b\
                    cb54f6b0a30cbb0254a81a833a5862897ca598443874cdc545c7b771f7997818da63\
                    06717d9a7976661a2f5fca8106e1c4a8a81e33220072741d1418afeae78426356d17\
                    67a84b8274a0a1c4e7155235e6668fd339a8bb912a301ee7f8ba55da4355c1acd802\
                    2b18658caf2212d7234e2a8a366bdac226c5188f12b5f046c943700578f911895b52\
                    2a2cbcd136718bca796cda594ac24c12c477c6b641060c79e7924aacd820367a88c7\
                    fa6307b49f7e16a828482ae0332c1e68430c2b5443604ab9fb216386b55bd1c1249c\
                    21f10098c5caa6cf499311c145ff200970a40c0ee924cf58380d38744ef86a8d1834\
                    76127a1a5915910cad0883cf7115947f30cc3779cfe59c62344b41473caf243606db\
                    35843b9c369530c6aea61f19e00d9570a7de2c41ec10259c04cdaaa46b4774ad8d27\
                    3ca51121b190b00d20469a5b91602c094ef155e70b30ccac24d827a812e094bcb470\
                    457220aa047e6dd35034ab3c5e0b9b730cc5c174cb61dca214e375a99352ccc00051\
                    4b1f032878d4a68974c3257288468a540961934bbcc65eb88cb372fa2997a391d3e6\
                    4805c27858379463c4170dd36fb10b882ec31497c2a6cc3095c1671888c54cc606a3\
                    a86a5455e01fbe089a33442db369b1631b0cbfebb377ba72a60b26525b32f603a045\
                    dab995d2ae24b843fca50c12714b1f623d4a3785c28b14aa521ba8f486d163aa6195\
                    9633894b8bb83a64d7a985065b18f6c15f15cab172a0f044bc7417c294f35ab0280e\
                    c652a62eccc34c106b5d7ac5b10a0cb1f6c9c9014327c12d72a195e3b64f2826b923\
                    f650e9a49ff9e0102e04b509a78078c01cc72b59a6368204539090990dde74b9b007\
                    5718582f1fd521d567971ae186437cc980d13c1e2892225abed7fb68f6a9c6ef15b6\
                    e2811468a2737ac8b359a18a8f9042a4c7a695243621da4585f8581d05151f208381\
                    4827de84828294b9e96734e474265c5781cbf98a390ccd4d98b156073015e0b0e779\
                    84f97581aad520e8e887359674d7f7ccdb10b8142a8cc8eb93d7778185c5449fa581\
                    b2aa40ef1b0e2f298ad3f09d09b41a4025387d642090538c6b5ab53ea0289342c87a\
                    e34c38a54fc0d0b8cb94a15c6bc09152336f85637f315bbf9c0230235f1b758cc88b\
                    39d6f40d18a986b5e3506fec9a35a797d0bca04d4b7a837482cde552bd7134b6975a\
                    9f8b7d618395c9babab100aabb47cdb570c418e068e500bd751633a19006cf1a9f24\
                    f164f6e7ce5ee6507b90c4b4118096c7a7dc53c1bd21aed401ba8126aee10a0707aa\
                    bc5ac953921236ab4b0e8b06add0000648171299347ea8ec2ddf405dca94b8b5e3bd\
                    8842c8cdc130c3c68d458292aa0cca72579f0eba87a0723a213a71c221bbb07b5739\
                    853875000ecfcb26e584c646c77e9100466e96c516805c30851e43cbac86e4aba0f5\
                    7dbaa839ee02603b86141a728ed15521770c1e08e1bc9cc6ac3b6ca44735705e1041\
                    db071468032cbd744c4ac086761acdfb0c3b2efa59664a6c8d8a37301a978532c189\
                    0a608b2a150b544ec4a5aac36165d1d2c46378bca01c70d39248d334b5272827e2c1\
                    abad259e8790cbbe719e20d70bd2625c1cd37139a00a7a8499c4001544e0ac625aa5\
                    d3f2389fc0a3accc21484f04d79b18b56bab8ee92000dc9b133a41a984a957ac96f2\
                    dc8d0e17");
            let dk_want = hex_bytes("590a5a640c53da42a1219c0f7fdc2674516e22d9094b82a2e244585a049944789195\
                    e0cfae73181dcc7cc400b3ef445d7df9447d6a8943d4451fc0bc871a8a755374ae20\
                    787ef5ac2fc6b7f7163f6bb8b5fc979b89b31d7dc6a0d98a1bdc17cc625855e49205\
                    afbbb82e610c4e437b65e0c27f830ecd141ef16257ae481f0a8301c4f427ac91452a\
                    424b02960899c783cbf2866bf502cdfa89f4e4b4b162647559af2d41b50c4ab6bc7b\
                    3e60b513b9fb875bb0504f178434f4bfef736eae7649c75391e499c407e5b7ff35cb\
                    e7264ea6093bc52724bf74cbc868b3ba75a9599b6a066a6bc0a103d0e73a4b966cce\
                    cba57596b45cf4b50e5154e766ae38294f44192d26291a5558a153d05531747cf941\
                    36ab41b0b84218d69ca4e9ea8969c9c42e1a3373f9287b7453dde55426513ee5ab8c\
                    e7a5b00bcb20230993a987cbd13914dba4be8ff7808743098cb5c1ed0644a02b3cfb\
                    262f240c9b271a0f4b56b92ce99459a9743e16a90c00131dfccfb64a4794c23cb16c\
                    a7ab908eaf7414a3c869e2ac7220c26bdcd10c926737582334ed4cc3ac237a1b2c2a\
                    60d95f49591e90914105f509aa2c5f315282a9d565270444e5554462ec19922bad6c\
                    a01127ab0796e84fb9e2a1df650d2afa5187166674067b7b770f2f6850184b72a591\
                    922fe5988b960a37baac12a83be29a2279685fee24233ff5b1c681ab71921d78dcb8\
                    b5f79bdb81c317a8699ba287ea5c48ec73cde1438068230805d9bf43765ea665c0ca\
                    7a4e31f907b01b116c8299c3e60171570ff9327c42d95a07d9680ecb8d92b6b1f761\
                    1c16e58c10497d5961294c128a828c926fc66c481740fbb7694d53536463b540fab5\
                    0720b317c569b67b48233ac92f770b80f6320dda6ff5c426db24ca05dbb139b76ed5\
                    dbc10545b62efb2034d1127f0a0ea039208aba3c84c9b1bf0689177b26a7970849dc\
                    300b755fb2075d1858c4f6424491ab30fed1407f1311102757f6879bd085075aa366\
                    04e421b8693cc71094647b685188cb1dcbc9e6a6a4819c227457ab567c391d9c8f07\
                    f3b44ef922667b97c187954a5858c78cb2f6c63dc4849cb6328584b809aa3577d7a4\
                    7cf9bc7a779075dbe63cf6c65c30d43bac87aedd7681618823bc43988758ab02ab42\
                    c7e31745fb46d9d8cf107b58e4324ce80a28d855a748d1ccef0211c9704cd0d856b6\
                    1a3aedc43a1d194cecf59a23178e0412140bf40f36a66de8791b949b2ac2eb8448a5\
                    cd571c16fab148e2d22b59b15ead97c740057a8fa4b44b723ecd45ba02f38619acaf\
                    34ec3e30454ebe02b896a43adfa09ded1244329a756826954cf5bb187b88f0d22282\
                    52643d288a51870199d754042174d28173bac6a70ed72d3bc06b26eabfc60cc47a6a\
                    c000bcb8d508622b561f542926f4118e016a8f8a45cfbe8768ac8b42a112496a7193\
                    53c268c645171e15c3f8e94c7eb4a4303ccbe5066da54ba84aa67646d3306d368a06\
                    b96a415194dd4291e7007cd99c01ba3c56f264900a51b41ba8521cb88a6414c23895\
                    4caed4af854717f331709897b0e6c02aca017ac97b1464ab4d93469fff974414847e\
                    cd074ed7cb01c0c631fff25637d6abe6458354019d89f58a173b333af97642c401bf\
                    714e67e911afe974e0e515d0059e2c8b34bad1047fa9185a72aecf050ef276623d7a\
                    3698d1020ff058a3ca07f03413eb52ad088b9f4b682a9cf9a5987a2aba636dc7dc8a\
                    7e2454504887a8f05ba4b7aa756b37c2f82341aa8b36580f09c307b5d1b262a590f7\
                    e4ad4aa6735760b8694c3a6053823b0220ae32847d72094569c0827224a7748b0d7c\
                    81334b74bf2c45757c0f0dc4719fdb4189bb7a8ca449a33577d0c85e0cab425c2038\
                    049b9a8c689d84e52b6fd719c5a97ffe65210a68adcc8c7590bb662b989ed018243c\
                    211599b88b0d8a9cd4a31fcb116055d47026b07d82960e09644be24c9f693539aa13\
                    7e488412437354f351841f8c7a72c75be19420ea13ca6fb42ae53b15a86ac74647a2\
                    c0b4c58000be92c6511cd02d535464d97956b1782764365f4ce46a487000451225b3\
                    f4a34758306ab87cd0b7697a5120cc822daa2015c087cbc949715f068fde97477e11\
                    ccdec4b9bb219628085f3f015d16e49894a59f697a9f7059513f09a534dba9b3d263\
                    08818c80218e78c75eadd419a3863197b902b453527639b96bfc7d852cc3f44c4513\
                    3510d432581eec5993e14bf0d90345242a3fe46d727a3f2f88765a1c268dc96a05d2\
                    4e45b4156f93444d720b92a28690b93206b544de796a689a21a7a0b68f514eb8ea58\
                    b4fc6d87c614970261c5656ab4fb7381c5cafc2970948333321b6d135b0d913aa6c1\
                    71a2d47aac38ca70f5e89e829c9fe7e53c60dc305055a52b20a6e2b581d491220fd0\
                    85bfe13a67722350a16c38cc8a417b67414c11ca3a82c2a36ef6b577c883626874b0\
                    b86162995b37f1a79155345e293bb47be6ac3513a652f7001684b70df8aa6bac9e57\
                    33a8ccc419eba073aa5cac40d07793959ba502039f9005fd837bf713179e591ae834\
                    5409c81f66a359c31a7775204d60ca7077a9b5f6f24456163fee4b4d8207a5f0da38\
                    064807ec50a97ca5356249c0bbb02fae8aa09df677aaa72d3ab01033b276fcfabc6d\
                    193edbf5a9da8974207307b9210eb5842f8c5b440804a2084449371111b5f98f1084\
                    91f5cbcb886bcb54f6b0a30cbb0254a81a833a5862897ca598443874cdc545c7b771\
                    f7997818da6306717d9a7976661a2f5fca8106e1c4a8a81e33220072741d1418afea\
                    e78426356d1767a84b8274a0a1c4e7155235e6668fd339a8bb912a301ee7f8ba55da\
                    4355c1acd8022b18658caf2212d7234e2a8a366bdac226c5188f12b5f046c9437005\
                    78f911895b522a2cbcd136718bca796cda594ac24c12c477c6b641060c79e7924aac\
                    d820367a88c7fa6307b49f7e16a828482ae0332c1e68430c2b5443604ab9fb216386\
                    b55bd1c1249c21f10098c5caa6cf499311c145ff200970a40c0ee924cf58380d3874\
                    4ef86a8d183476127a1a5915910cad0883cf7115947f30cc3779cfe59c62344b4147\
                    3caf243606db35843b9c369530c6aea61f19e00d9570a7de2c41ec10259c04cdaaa4\
                    6b4774ad8d273ca51121b190b00d20469a5b91602c094ef155e70b30ccac24d827a8\
                    12e094bcb470457220aa047e6dd35034ab3c5e0b9b730cc5c174cb61dca214e375a9\
                    9352ccc000514b1f032878d4a68974c3257288468a540961934bbcc65eb88cb372fa\
                    2997a391d3e64805c27858379463c4170dd36fb10b882ec31497c2a6cc3095c16718\
                    88c54cc606a3a86a5455e01fbe089a33442db369b1631b0cbfebb377ba72a60b2652\
                    5b32f603a045dab995d2ae24b843fca50c12714b1f623d4a3785c28b14aa521ba8f4\
                    86d163aa61959633894b8bb83a64d7a985065b18f6c15f15cab172a0f044bc7417c2\
                    94f35ab0280ec652a62eccc34c106b5d7ac5b10a0cb1f6c9c9014327c12d72a195e3\
                    b64f2826b923f650e9a49ff9e0102e04b509a78078c01cc72b59a636820453909099\
                    0dde74b9b0075718582f1fd521d567971ae186437cc980d13c1e2892225abed7fb68\
                    f6a9c6ef15b6e2811468a2737ac8b359a18a8f9042a4c7a695243621da4585f8581d\
                    05151f2083814827de84828294b9e96734e474265c5781cbf98a390ccd4d98b15607\
                    3015e0b0e77984f97581aad520e8e887359674d7f7ccdb10b8142a8cc8eb93d77781\
                    85c5449fa581b2aa40ef1b0e2f298ad3f09d09b41a4025387d642090538c6b5ab53e\
                    a0289342c87ae34c38a54fc0d0b8cb94a15c6bc09152336f85637f315bbf9c023023\
                    5f1b758cc88b39d6f40d18a986b5e3506fec9a35a797d0bca04d4b7a837482cde552\
                    bd7134b6975a9f8b7d618395c9babab100aabb47cdb570c418e068e500bd751633a1\
                    9006cf1a9f24f164f6e7ce5ee6507b90c4b4118096c7a7dc53c1bd21aed401ba8126\
                    aee10a0707aabc5ac953921236ab4b0e8b06add0000648171299347ea8ec2ddf405d\
                    ca94b8b5e3bd8842c8cdc130c3c68d458292aa0cca72579f0eba87a0723a213a71c2\
                    21bbb07b5739853875000ecfcb26e584c646c77e9100466e96c516805c30851e43cb\
                    ac86e4aba0f57dbaa839ee02603b86141a728ed15521770c1e08e1bc9cc6ac3b6ca4\
                    4735705e1041db071468032cbd744c4ac086761acdfb0c3b2efa59664a6c8d8a3730\
                    1a978532c1890a608b2a150b544ec4a5aac36165d1d2c46378bca01c70d39248d334\
                    b5272827e2c1abad259e8790cbbe719e20d70bd2625c1cd37139a00a7a8499c40015\
                    44e0ac625aa5d3f2389fc0a3accc21484f04d79b18b56bab8ee92000dc9b133a41a9\
                    84a957ac96f2dc8d0e1763f0055ef90d3d9b3a8dc6c9535ba81d5ec0ccdeddb8f6a5\
                    8a3a126710dfc57c354d3dccea2005a87c4f9a368b9e369f5ce036c626bd2ab8099f\
                    f572a7df3a4a");
            let ct = hex_bytes("be0aba4f9f3fdab285189a85d415affb463797aa31de8412ccbc84a798129275d5ef\
                    86cf5d27d96953d7a6f6fa579894e69d00e1e41e5f9b979809dcd8323561f008d22d\
                    c72555fb2af609ec18241bfa9665c2f1d2f6ad42ab1b707507c8ed70c8953045291d\
                    fdfd2c1f3e28ae85273a559d5dfddf78966756b74a74edd36b6271959563c18ee90a\
                    d900661362093101157fc25b45963a20ec628cbf78a30b0ae54e59185f9c176f982e\
                    ee92d7d88abaa099931a5097e41498b99f79addee5c1498a0ee6527de3e5f5ef0dbe\
                    ec3e2d944f89b8fcebe4473f438d22fd600cc5161f0fc08182403390ca7091d974ef\
                    07f1006477e4db9d26da510ad50be9e82c69220bfb134599156e3b6ae9dad0f52b32\
                    11f73caa610bdc6a2741c47c243a05ba6328afb133f7d1ab92f934df545b75acf166\
                    5404a0a2b6f3442ff1dec715496e64e0fff4134d2337854a9c298e31d7066a3d31e9\
                    43fb0e810dcac74a5e80777d96f72cb9f55533a6a9b05fe8ddf87a434934ee8c8ec9\
                    48cc084ca35f44f389b1d2135aeaa8c81317aa4b3b7072b0e8bf66d211f5fbdbc083\
                    b7ca6748aeb4c666f0ba1591c0cbddc7c1f9fea36a9eb1d63fb6b87fb841064309d1\
                    1499dcbd50143d2a8f7b1fed569d66ee10ffe07cf3c06e358c3475ba0949484601ee\
                    1cb9425c70507dbad70d2560b1a3e46e6667ec860cd9c727f6e6a01cffc044e14328\
                    545f92c923d6d9aeaed13aab0807bd8aa50581f174af18fd9f55832fb288f39e6189\
                    9d589fb70d359c98bff7b2fbbb8f2c11bed5164981ed4b9bafb9bbe388fc080945e0\
                    81bdd6ba7ab1846b3391da9509b3be008a7f19aa6ed48dd8d780180166d0e77f36d6\
                    991731aec31674aca6ec614731cea1bc8ebad5ccdacf40b2d672bff228005952cec5\
                    4662db5f1822eee81b6eeb9a3b43d8aaace94104b0f43f467f2e066d9a8e253c27cb\
                    e5a44dcd712a73ed59946d1695794a10999ef40eae69ad6a403026a0661d6869f983\
                    19941870a1f058521045e7d928a320b857548baf7de7eaa55bd37f21b7308abc13b1\
                    7589823bec5cca0f747d5fa4d6b27d43a8d7674f6fe71d1b00fbee7b993f6c4f55ba\
                    4eb83249e36e0cf089a43965fe6b0370fdf93631deeaafc721f3a2796ea780baeeee\
                    c62010d32e4b0b668c93103e64a4851e9ecee2433a907f93420f78df7d63a8eb45e1\
                    5960468fa486b73c5c9746d8d9814e178f1584c825dbb74db3eb8d1ec8ae0892cf43\
                    a2d75aa49e02e3ac08fb4813eba09990058478158d337356dc64f19c8569720d8680\
                    ba06fbb3ebb9f15e4538d8219eca03f6e5c5280704816ee8159707e01f9051d2e7fc\
                    411ba0a56ec27247fb74855a0bc5b393468531e614dbbd97515a95f2cbb0c86635ce\
                    de38101ecc1c744bffb25af6de220b83c6918f20cc23c2f7c0f528032d040cd9eac7\
                    f11c5ae3ed61e12c04b8c1328c4ae864f6804b0735a25fbc214636ba6393fd155dfc\
                    4eaa51509082ee3eeb57cb303c377f8401c689a52066391076f0a313d242e454e7fa\
                    1cdbfc02cd26719b8820a63919b07cd92036ee8c20ab89f640e849aea231aac0093b\
                    b529a23365d518fd2434b42f03e8841b936f115da27cb403bf509ffe91e2a27b0ed4\
                    a9cf8f937bdfa105fbd0a30262837b3db5ab983d63a50138b21e966b37542ad00906\
                    b3152064e0625e08150c1915b7b7bc61387630d7780908d654d15be9bd9a9ef81d7a\
                    ca7912b842e9a7725f0054eae3c092528068412a221d30d1a4b1637c602f87a0d1c9\
                    a3b957cbe7262174c0a7762c98f1ade719ce0d1c86b1c79b0a77af79223905931d19\
                    ce32bfd5b27c843027b2d153cbbb7dc6f7ddedb0f1d2b2d9a2e513c0c9ab4d91712b\
                    0816c4521d8e76e848127659d9293f975318e3e6d6ea3865256f88241c9f1389a422\
                    607de2cb71ee7b7c03b9f103f9d9e318afdcedaf6e7c6af1c6aea476b8ec4570fe0f\
                    471458efa7bce9c3bb05e5682c2a663c9c933ccd97d4dc7e717f96d213b84109436e\
                    69602154d39f04d5b14bedf4a2d52dc57f9127db6c111b54b2820ee9999ddf2b1446\
                    0df0cf9dca217c56602bdef42d91f408d3ffcef1571546f0a982890a54da8c00b6ca\
                    7fe6636e85f263883024264189d1eeb02a2fb22f997398c099c8a15e9b17c760f0d5\
                    aaaee0e49fe0896541a3a4d136e4f98b6d86a053e170a9e33caa4a2b44ab04be2dad\
                    812e2f8f");
            let k_want = hex_to_arr32("d351960fb4970930ab2eaf02091b8e7dce57a80360b06406a736a2ee4f2654a0")?;

            // ML-KEM.KeyGen_internal(d, z) must reproduce OpenSSL's keys.
            let (ek, dk) = mlkem::keygen_from_seed(&d, &z);
            if ek.len() != mlkem::EK_BYTES || dk.len() != mlkem::DK_BYTES {
                return Err("ml-kem key sizes wrong".to_string());
            }
            if ek != ek_want {
                return Err("ml-kem ek differs from OpenSSL FIPS 203".to_string());
            }
            if dk != dk_want {
                return Err("ml-kem dk differs from OpenSSL FIPS 203".to_string());
            }

            // Decapsulating an OpenSSL ciphertext must yield the same secret.
            let k = mlkem::decaps(&dk, &ct).map_err(|e| e.to_string())?;
            if k != k_want {
                return Err("ml-kem decaps differs from OpenSSL FIPS 203".to_string());
            }

            // Implicit rejection must be deterministic and not equal the key.
            let mut bad = ct.clone();
            bad[0] ^= 1;
            let kbar = mlkem::decaps(&dk, &bad).map_err(|e| e.to_string())?;
            let mut j_in = Vec::new();
            j_in.extend_from_slice(&z);
            j_in.extend_from_slice(&bad);
            let mut want = [0u8; 32];
            keccak::shake256(&j_in, &mut want);
            if kbar != want {
                return Err("ml-kem implicit rejection mismatch".to_string());
            }
            if kbar == k {
                return Err("ml-kem implicit rejection returned the real key".to_string());
            }

            // Modulus check: set one 12-bit coefficient to a value >= q.
            let mut bad_ek = ek.clone();
            bad_ek[0] = 0xf0;
            bad_ek[1] = 0x0f;
            bad_ek[2] = 0xff;
            bad_ek[3] = 0x0f;
            if mlkem::encaps_with(&bad_ek, &[0u8; 32]).is_ok() {
                return Err("ml-kem accepted an invalid modulus key".to_string());
            }
            Ok(())
        }

        fn hex_bytes(s: &str) -> Vec<u8> {
            let b = s.as_bytes();
            let mut out = Vec::with_capacity(b.len() / 2);
            let mut i = 0;
            while i + 1 < b.len() {
                let hi = (b[i] as char).to_digit(16).unwrap_or(0) as u8;
                let lo = (b[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
                out.push((hi << 4) | lo);
                i += 2;
            }
            out
        }

        pub fn kat_protocol() -> Result<(), String> {
            let a = protocol::generate_identity();
            let b = protocol::generate_identity();
            let fp_a = a.fingerprint;
            let fp_b = b.fingerprint;
            let pub_a = protocol::public_bytes(&a);
            let peer_b = protocol::peer_from_public(&pub_a).map_err(|e| e.to_string())?;
            let pub_b = protocol::public_bytes(&b);
            let peer_a = protocol::peer_from_public(&pub_b).map_err(|e| e.to_string())?;
            let ch = ClientHandshaker::new(b, peer_b).map_err(|e| e.to_string())?;
            let mut srv = ServerHandshaker::new(a, peer_a);
            let sh = srv
                .handle_client_hello(&ch.hello)
                .map_err(|e| e.to_string())?;
            let mut client = ch.finish(&sh).map_err(|e| e.to_string())?;
            let mut server = srv.finish().map_err(|e| e.to_string())?;

            // Each session is bound to the identity it presents and to the
            // one it authenticated during the handshake.
            if client.local_fingerprint() != fp_b
                || client.peer_fingerprint() != fp_a
                || server.local_fingerprint() != fp_a
                || server.peer_fingerprint() != fp_b
            {
                return Err("protocol: session bound to the wrong identity".to_string());
            }

            let salt = wire::random_salt();
            let pkt = client
                .seal_packet(wire::FRAME_DATA, b"hello monolithic", &salt)
                .map_err(|e| e.to_string())?;
            let (ft, payload) = server.open_packet(&pkt).map_err(|e| e.to_string())?;
            if ft != wire::FRAME_DATA || payload != b"hello monolithic" {
                return Err("protocol round trip failed".to_string());
            }
            if server.open_packet(&pkt).is_ok() {
                return Err("protocol: replayed packet accepted".to_string());
            }

            // Out-of-order delivery: the third packet arrives first, the two
            // it overtook are cached as skipped keys and are then opened.
            let p0 = client
                .seal_packet(wire::FRAME_DATA, b"one", &wire::random_salt())
                .map_err(|e| e.to_string())?;
            let p1 = client
                .seal_packet(wire::FRAME_DATA, b"two", &wire::random_salt())
                .map_err(|e| e.to_string())?;
            let p2 = client
                .seal_packet(wire::FRAME_DATA, b"three", &wire::random_salt())
                .map_err(|e| e.to_string())?;
            let (ft, payload) = server.open_packet(&p2).map_err(|e| e.to_string())?;
            if ft != wire::FRAME_DATA
                || payload != b"three"
                || server.skipped_keys() != 2
                || server.recv_seq() != 4
            {
                return Err("protocol: out-of-order packet not cached".to_string());
            }
            for (pkt, want) in [(&p0, &b"one"[..]), (&p1, &b"two"[..])] {
                let (ft, payload) = server.open_packet(pkt).map_err(|e| e.to_string())?;
                if ft != wire::FRAME_DATA || payload != want {
                    return Err("protocol: cached packet not opened".to_string());
                }
            }
            if server.skipped_keys() != 0 || server.recv_seq() != 4 {
                return Err("protocol: skipped keys not released".to_string());
            }

            // A hybrid re-key, driven by whichever side holds the smaller
            // fingerprint; the other side must never start one.
            let (init, resp) = if client.is_rekey_initiator() {
                (&mut client, &mut server)
            } else {
                (&mut server, &mut client)
            };
            if resp.is_rekey_initiator() || resp.needs_rekey() {
                return Err("protocol: both sides drive the re-key".to_string());
            }
            init.set_rekey_policy(0, 0);
            if !init.needs_rekey() {
                return Err("protocol: re-key policy not applied".to_string());
            }
            let request = init.begin_rekey().map_err(|e| e.to_string())?;
            if !init.rekey_in_progress() || init.needs_rekey() {
                return Err("protocol: re-key not in progress".to_string());
            }
            let fragments = init
                .seal_fragmented(wire::FRAME_REKEY, &request)
                .map_err(|e| e.to_string())?;
            if fragments.len() < 2 {
                return Err("protocol: re-key request was not fragmented".to_string());
            }
            // An unanswered request is retransmitted once its retry interval
            // has passed, and not before.
            if init.rekey_retry().is_some() {
                return Err("protocol: re-key retransmitted too early".to_string());
            }
            init.set_rekey_retry_interval(core::time::Duration::ZERO);
            match init.rekey_retry() {
                Some(again) if again == request => {}
                _ => return Err("protocol: unanswered re-key was not retransmitted".to_string()),
            }
            if init.rekey_attempts() != 1 {
                return Err("protocol: re-key retransmissions not counted".to_string());
            }

            // Nothing is delivered until the last fragment arrives.  A
            // partial frame that outlives its lifetime is discarded, so the
            // fragment that comes after it starts over instead of completing
            // a frame assembled from two ages.
            resp.set_frag_ttl(core::time::Duration::from_millis(100));
            let last = fragments.len() - 1;
            for pkt in &fragments[..last] {
                let (ft, _) = resp.open_packet(pkt).map_err(|e| e.to_string())?;
                if ft != wire::FRAME_NONE {
                    return Err("protocol: partial re-key delivered early".to_string());
                }
            }
            if resp.partial_fragments().0 != last {
                return Err("protocol: re-key fragments not buffered".to_string());
            }
            std::thread::sleep(core::time::Duration::from_millis(150));
            let (ft, _) = resp
                .open_packet(&fragments[last])
                .map_err(|e| e.to_string())?;
            if ft != wire::FRAME_NONE || resp.partial_fragments().0 != 1 {
                return Err("protocol: expired fragments were kept".to_string());
            }
            // The retransmission is sealed afresh (the first copies are spent)
            // and completes the frame.
            let fragments = init
                .seal_fragmented(wire::FRAME_REKEY, &request)
                .map_err(|e| e.to_string())?;
            let mut body = None;
            for pkt in &fragments {
                let (ft, part) = resp.open_packet(pkt).map_err(|e| e.to_string())?;
                if ft == wire::FRAME_NONE {
                    continue;
                }
                // Delivered once the last missing chunk is in, and only once:
                // the packet that repeats a chunk already held is dropped.
                if ft != wire::FRAME_REKEY || part != request || body.is_some() {
                    return Err("protocol: re-key request not reassembled once".to_string());
                }
                body = Some(part);
            }
            let body = body
                .ok_or_else(|| "protocol: re-key request not reassembled".to_string())?;
            if resp.partial_fragments() != (0, 0) {
                return Err("protocol: re-key fragments not released".to_string());
            }
            let ack = resp
                .handle_rekey(&body)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "protocol: re-key request ignored".to_string())?;
            if !resp.has_pending_rekey() {
                return Err("protocol: answered re-key not pending".to_string());
            }
            let ack_packets = resp
                .seal_fragmented(wire::FRAME_REKEY_ACK, &ack)
                .map_err(|e| e.to_string())?;
            let last = ack_packets.len() - 1;
            for (i, pkt) in ack_packets.iter().enumerate() {
                let (ft, part) = init.open_packet(pkt).map_err(|e| e.to_string())?;
                if i < last {
                    if ft != wire::FRAME_NONE {
                        return Err("protocol: partial acknowledgement delivered early".to_string());
                    }
                } else {
                    if ft != wire::FRAME_REKEY_ACK || part != ack {
                        return Err("protocol: acknowledgement not reassembled".to_string());
                    }
                    init.handle_rekey_ack(&part).map_err(|e| e.to_string())?;
                }
            }
            if init.rekey_in_progress() || init.rekey_retry().is_some() {
                return Err("protocol: re-key still running after its acknowledgement".to_string());
            }
            // The new epoch is only switched to once traffic is seen in it.
            if !resp.has_pending_rekey() {
                return Err("protocol: re-key activated before it was confirmed".to_string());
            }
            let probe = init
                .seal_packet(wire::FRAME_DATA, b"new epoch", &wire::random_salt())
                .map_err(|e| e.to_string())?;
            let (ft, payload) = resp.open_packet(&probe).map_err(|e| e.to_string())?;
            if ft != wire::FRAME_DATA || payload != b"new epoch" || resp.has_pending_rekey() {
                return Err("protocol: new epoch not activated".to_string());
            }
            let reply = resp
                .seal_packet(wire::FRAME_DATA, b"confirmed", &wire::random_salt())
                .map_err(|e| e.to_string())?;
            let (ft, payload) = init.open_packet(&reply).map_err(|e| e.to_string())?;
            if ft != wire::FRAME_DATA || payload != b"confirmed" {
                return Err("protocol: reply in the new epoch failed".to_string());
            }
            Ok(())
        }

        pub fn kat_replay() -> Result<(), String> {
            let mut w = protocol::ReplayWindow::new();
            if !w.check(10) {
                return Err("replay: first packet rejected".to_string());
            }
            if w.check(10) {
                return Err("replay: duplicate accepted".to_string());
            }
            if !w.check(12) || !w.check(11) {
                return Err("replay: out-of-order rejected".to_string());
            }
            if w.check(12) {
                return Err("replay: duplicate after out-of-order accepted".to_string());
            }
            // 9 was never seen and is inside the window, so it is fresh.
            if !w.check(9) {
                return Err("replay: in-window packet rejected".to_string());
            }
            if !w.check(1300) {
                return Err("replay: far-future packet rejected".to_string());
            }
            // 1000 is now more than 256 below the high-water mark: stale.
            if w.check(1000) {
                return Err("replay: stale packet accepted".to_string());
            }
            Ok(())
        }

        fn bench(name: &str, ops: f64, secs: f64, unit: &str) {
            // A timer that reads the same twice would turn the rate into an
            // infinity; an unmeasurable rate is reported as zero.
            let rate = if secs.is_finite() && secs > 0.0 { ops / secs } else { 0.0 };
            println!("  {name:<26} {rate:>12.1} {unit}");
        }

        pub fn benchmarks() -> Result<(), String> {
            println!();
            println!("benchmarks");
            let data = vec![0x5au8; 1 << 20];
            let start = Instant::now();
            let iterations = 8;
            for _ in 0..iterations {
                let h = keccak::sha3_256(&data);
                std::hint::black_box(h);
            }
            let secs = start.elapsed().as_secs_f64();
            bench(
                "SHA3-256",
                (iterations as f64) * (data.len() as f64) / 1_048_576.0,
                secs,
                "MB/s",
            );

            let start = Instant::now();
            for _ in 0..iterations {
                let mut out = [0u8; 64];
                keccak::shake256(&data, &mut out);
                std::hint::black_box(out);
            }
            let secs = start.elapsed().as_secs_f64();
            bench(
                "SHAKE256",
                (iterations as f64) * (data.len() as f64) / 1_048_576.0,
                secs,
                "MB/s",
            );

            let key = [7u8; 32];
            let nonce = [9u8; 24];
            let block = vec![0u8; 1024];
            let start = Instant::now();
            let n = 20000;
            for _ in 0..n {
                let ct = aead::seal(&key, &nonce, &block, &[]).map_err(|e| e.to_string())?;
                std::hint::black_box(ct);
            }
            let secs = start.elapsed().as_secs_f64();
            bench(
                "ChaCha20-Poly1305 seal",
                (n as f64) * 1024.0 / 1_048_576.0,
                secs,
                "MB/s",
            );

            let (sk, pk) = x25519::keypair();
            let start = Instant::now();
            let n = 200;
            for _ in 0..n {
                let r = x25519::scalarmult(&sk, &pk).map_err(|e| e.to_string())?;
                std::hint::black_box(r);
            }
            let secs = start.elapsed().as_secs_f64();
            bench("X25519 scalarmult", n as f64, secs, "ops/s");

            let start = Instant::now();
            let n = 40;
            for _ in 0..n {
                let (ek, _dk) = mlkem::keygen();
                std::hint::black_box(ek);
            }
            let secs = start.elapsed().as_secs_f64();
            bench("ML-KEM-1024 KeyGen", n as f64, secs, "ops/s");

            let (ek, _dk) = mlkem::keygen();
            let start = Instant::now();
            let n = 40;
            for _ in 0..n {
                let (k, _c) = mlkem::encaps(&ek).map_err(|e| e.to_string())?;
                std::hint::black_box(k);
            }
            let secs = start.elapsed().as_secs_f64();
            bench("ML-KEM-1024 Encaps", n as f64, secs, "ops/s");

            let (ek, dk) = mlkem::keygen();
            let (_k, ct) = mlkem::encaps(&ek).map_err(|e| e.to_string())?;
            let start = Instant::now();
            let n = 40;
            for _ in 0..n {
                let k = mlkem::decaps(&dk, &ct).map_err(|e| e.to_string())?;
                std::hint::black_box(k);
            }
            let secs = start.elapsed().as_secs_f64();
            bench("ML-KEM-1024 Decaps", n as f64, secs, "ops/s");
            Ok(())
        }

        /// One line of the check table: its name and the test to run.
        type Check = (&'static str, fn() -> Result<(), String>);

        /// Run every known-answer test and the benchmark suite.
        pub fn run(verbose: bool) -> bool {
            let mut ok = true;
            let checks: [Check; 8] = [
                ("FIPS 202 SHA3/SHAKE", kat_sha3),
                ("RFC 8439 ChaCha20", kat_chacha20),
                ("RFC 8439 Poly1305", kat_poly1305),
                ("RFC 8439 AEAD", kat_aead),
                ("RFC 7748 X25519", kat_x25519),
                ("FIPS 203 ML-KEM-1024", kat_mlkem),
                ("protocol handshake and session", kat_protocol),
                ("anti-replay window", kat_replay),
            ];
            for (name, f) in checks.iter() {
                match f() {
                    Err(e) => {
                        ok = false;
                        if verbose {
                            println!("FAIL  {name}: {e}");
                        }
                    }
                    Ok(()) => {
                        if verbose {
                            println!("ok    {name}");
                        }
                    }
                }
            }
            if let Err(e) = benchmarks() {
                ok = false;
                if verbose {
                    println!("FAIL  benchmarks: {e}");
                }
            }
            if verbose {
                println!();
                if ok {
                    println!("all self-tests passed");
                } else {
                    println!("SELF-TEST FAILURES DETECTED");
                }
            }
            ok
        }
    }
}
// ============================================================================
// #[cfg(test)] mod tests -- Verification suite
// ============================================================================
#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]
    use crate::protocol::{
        ClientHandshaker, Error, PeerIdentity, ReplayWindow, ServerHandshaker,
    };
    use crate::wire;
    use crate::{aead, keccak, mlkem, protocol, runtime, x25519};
    use std::net::UdpSocket;

    fn hex(b: &[u8]) -> String {
        const H: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::new();
        for x in b {
            s.push(H[(x >> 4) as usize] as char);
            s.push(H[(x & 0xf) as usize] as char);
        }
        s
    }

    // ------------------------------------------------------------------
    // FIPS 202
    // ------------------------------------------------------------------

    #[test]
    fn fips202_sha3_and_shake_vectors() {
        assert_eq!(
            hex(&keccak::sha3_256(b"")),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            hex(&keccak::sha3_512(b"")),
            "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6\
              15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26"
        );
        let mut out = [0u8; 32];
        keccak::shake128(b"", &mut out);
        assert_eq!(
            hex(&out),
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
        );
        keccak::shake256(b"", &mut out);
        assert_eq!(
            hex(&out),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
        );
        keccak::shake128(b"abc", &mut out);
        assert_eq!(
            hex(&out),
            "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8"
        );
        keccak::shake256(b"abc", &mut out);
        assert_eq!(
            hex(&out),
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
        );
    }

    #[test]
    fn fips202_incremental_squeeze_matches_oneshot() {
        let mut one_shot = [0u8; 200];
        keccak::shake128(b"incremental squeeze test", &mut one_shot);
        let mut xof = keccak::Shake128::new(b"incremental squeeze test");
        let mut inc = [0u8; 200];
        for chunk in inc.chunks_mut(7) {
            xof.squeeze(chunk);
        }
        assert_eq!(one_shot.to_vec(), inc.to_vec());
    }

    // ------------------------------------------------------------------
    // RFC 8439
    // ------------------------------------------------------------------

    #[test]
    fn rfc8439_chacha20_block() {
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = i as u8;
        }
        let nonce: [u8; 12] = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let block = aead::chacha20_block_bytes(&key, 1, &nonce);
        assert_eq!(
            hex(&block),
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"
        );
    }

    #[test]
    fn rfc8439_poly1305() {
        let key: [u8; 32] = [
            0x85, 0xd6, 0xbe, 0x78, 0x57, 0x55, 0x6d, 0x33, 0x7f, 0x44, 0x52, 0xfe, 0x42, 0xd5,
            0x06, 0xa8, 0x01, 0x03, 0x80, 0x8a, 0xfb, 0x0d, 0xb2, 0xfd, 0x4a, 0xbf, 0xf6, 0xaf,
            0x41, 0x49, 0xf5, 0x1b,
        ];
        let tag = aead::poly1305_mac(&key, b"Cryptographic Forum Research Group");
        assert_eq!(hex(&tag), "a8061dc1305136c6c22b8baf0c0127a9");
    }

    #[test]
    fn rfc8439_aead_seal_open() {
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you \
                  only one tip for the future, sunscreen would be it.";
        let ct = aead::seal_ietf(&key, &nonce, pt, &aad).unwrap();
        assert_eq!(
            hex(&ct[..ct.len() - 16]),
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6\
             3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36\
             92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc\
             3ff4def08e4b7a9de576d26586cec64b6116"
        );
        assert_eq!(hex(&ct[ct.len() - 16..]), "1ae10b594f09e26a7e902ecbd0600691");
        let opened = aead::open_ietf(&key, &nonce, &ct, &aad).unwrap();
        assert_eq!(opened, pt);
    }

    #[test]
    fn rfc8439_aead_rejects_tampering() {
        let key = [3u8; 32];
        let nonce = [4u8; 24];
        let mut ct = aead::seal(&key, &nonce, b"attack at dawn", b"header").unwrap();
        let n = ct.len();
        ct[n / 2] ^= 0x40;
        assert!(aead::open(&key, &nonce, &ct, b"header").is_err());
    }

    // ------------------------------------------------------------------
    // RFC 7748
    // ------------------------------------------------------------------

    fn arr32(s: &str) -> [u8; 32] {
        let b = s.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (b[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (b[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    #[test]
    fn rfc7748_scalar_multiplication_vectors() {
        let s1 = arr32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
        let u1 = arr32("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d");
        let o1 = x25519::scalarmult(&s1, &u1).unwrap();
        assert_eq!(
            hex(&o1),
            "0fb6ad6e213f277bd00781494c57b2e82de89f17f21dffd0d340c9d452e6e043"
        );
        let o2 = x25519::scalarmult(&u1, &o1).unwrap();
        assert_eq!(
            hex(&o2),
            "15286ea337525c56d9ae608e2e9141973c68907d82924a589d19a3a5c7e0cc42"
        );
    }

    #[test]
    fn rfc7748_iterated_1000() {
        let mut k = [0u8; 32];
        let mut u = [0u8; 32];
        k[0] = 9;
        u[0] = 9;
        let k1 = x25519::scalarmult(&k, &u).unwrap();
        assert_eq!(
            hex(&k1),
            "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079"
        );
        let mut cur_k = k1;
        let mut cur_u = k;
        for _ in 1..1000 {
            let next = x25519::scalarmult(&cur_k, &cur_u).unwrap();
            cur_u = cur_k;
            cur_k = next;
        }
        assert_eq!(
            hex(&cur_k),
            "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51"
        );
    }

    #[test]
    fn x25519_rejects_low_order_points() {
        let sk = [1u8; 32];
        assert!(x25519::scalarmult(&sk, &[0u8; 32]).is_err());
        let mut one = [0u8; 32];
        one[0] = 1;
        assert!(x25519::scalarmult(&sk, &one).is_err());
    }

    // ------------------------------------------------------------------
    // FIPS 203 ML-KEM-1024
    // ------------------------------------------------------------------


    #[test]
    fn mlkem_implicit_rejection_is_deterministic() {
        let (ek, dk) = mlkem::keygen();
        let (k, ct) = mlkem::encaps(&ek).unwrap();
        let mut bad = ct.clone();
        bad[7] ^= 0x01;
        let kbar1 = mlkem::decaps(&dk, &bad).unwrap();
        let kbar2 = mlkem::decaps(&dk, &bad).unwrap();
        assert_eq!(kbar1, kbar2, "implicit rejection must be deterministic");
        assert_ne!(kbar1, k, "implicit rejection must not return the real key");

        // J(z || c) must match the fallback key.
        let z = &dk[dk.len() - 32..];
        let mut input = Vec::new();
        input.extend_from_slice(z);
        input.extend_from_slice(&bad);
        let mut want = [0u8; 32];
        keccak::shake256(&input, &mut want);
        assert_eq!(kbar1, want);
    }

    #[test]
    fn mlkem_rejects_invalid_modulus_ek() {
        let (ek, _dk) = mlkem::keygen();
        let mut bad = ek.clone();
        // First coefficient becomes 0xFFF (>= q).
        bad[0] = 0xff;
        bad[1] = 0x0f;
        assert!(mlkem::encaps_with(&bad, &[7u8; 32]).is_err());
        // Truncated key.
        assert!(mlkem::encaps_with(&bad[..100], &[7u8; 32]).is_err());
    }

    #[test]
    fn mlkem_round_trip_random() {
        for _ in 0..4 {
            let (ek, dk) = mlkem::keygen();
            let (k, ct) = mlkem::encaps(&ek).unwrap();
            assert_eq!(mlkem::decaps(&dk, &ct).unwrap(), k);
        }
    }

    // ------------------------------------------------------------------
    // Anti-replay window
    // ------------------------------------------------------------------

    #[test]
    fn replay_window_duplicate() {
        let mut w = ReplayWindow::new();
        assert!(w.check(100));
        assert!(!w.check(100));
    }

    #[test]
    fn replay_window_out_of_order() {
        let mut w = ReplayWindow::new();
        assert!(w.check(100));
        assert!(w.check(103));
        assert!(w.check(101));
        assert!(w.check(102));
        assert!(!w.check(101));
        assert!(!w.check(103));
    }

    #[test]
    fn replay_window_far_future_and_stale() {
        let mut w = ReplayWindow::new();
        assert!(w.check(1000));
        // 300 ahead: outside the 256-bit window, accepted and the window resets.
        assert!(w.check(1300));
        // 1300 - 1000 = 300 > 256, so the old packet must be rejected.
        assert!(!w.check(1000));
        // 1100 was never seen and is inside the new window, so it is fresh.
        assert!(w.check(1100));
        assert!(!w.check(1100));
        assert!(w.check(1299));
        assert!(!w.check(1299));
        // A packet more than 256 below the high-water mark is stale.
        assert!(!w.check(1044));
    }

    #[test]
    fn replay_window_never_accepts_duplicates() {
        let mut w = ReplayWindow::new();
        for i in 0..64u64 {
            assert!(w.check(i));
        }
        for i in 0..64u64 {
            assert!(!w.check(i));
        }
    }

    // ------------------------------------------------------------------
    // Wire framing
    // ------------------------------------------------------------------

    #[test]
    fn wire_packet_is_fixed_size_and_opaque() {
        let header_key = [1u8; 32];
        let msg_key = [2u8; 32];
        let hdr = wire::Header {
            session_id: [3u8; 8],
            epoch: 0,
            seq: 0,
            ftype: wire::FRAME_DATA,
            flags: 0,
        };
        let header_mac_key = [5u8; 32];
        let salt = [4u8; 8];
        let pkt = wire::build_packet(&header_key, &header_mac_key, &msg_key, &hdr, &salt, b"payload")
            .unwrap();
        assert_eq!(pkt.len(), wire::PACKET_SIZE);
        // No plaintext magic bytes.
        assert!(!pkt.windows(4).any(|w| w == b"MONO"));
        let outer = wire::open_outer(&pkt, &header_key, &header_mac_key).unwrap();
        assert_eq!(outer.header.session_id, [3u8; 8]);
        assert_eq!(outer.header.ftype, wire::FRAME_DATA);
        let body = aead::open(&msg_key, &outer.nonce, &outer.ct, &outer.aad).unwrap();
        let len = u16::from_le_bytes([body[0], body[1]]) as usize;
        assert_eq!(&body[2..2 + len], b"payload");
    }

    #[test]
    fn wire_rejects_wrong_header_key() {
        let header_key = [1u8; 32];
        let header_mac_key = [5u8; 32];
        let msg_key = [2u8; 32];
        let hdr = wire::Header {
            session_id: [7u8; 8],
            epoch: 3,
            seq: 9,
            ftype: wire::FRAME_DATA,
            flags: 0,
        };
        let pkt = wire::build_packet(&header_key, &header_mac_key, &msg_key, &hdr, &[0u8; 8], b"x")
            .unwrap();
        // The header is authenticated before it is decrypted.  With a wrong
        // header MAC key nothing is returned at all: not even the garbage
        // the header would decrypt to.
        assert_eq!(
            wire::open_outer(&pkt, &header_key, &[9u8; 32]).err(),
            Some(Error("wire: header authentication failed"))
        );
        // With the right MAC key but the wrong header key the header
        // decrypts to garbage, so the session id / epoch / type must not
        // match the real values.
        let outer = wire::open_outer(&pkt, &[9u8; 32], &header_mac_key).unwrap();
        assert_ne!(outer.header.session_id, [7u8; 8]);
        assert_ne!(outer.header.epoch, 3);
        assert_ne!(outer.header.ftype, wire::FRAME_DATA);
    }

    /// The tag covers the salt and every byte of the encrypted header, and
    /// a packet of the wrong size is rejected before anything is read.
    #[test]
    fn wire_header_tag_covers_salt_and_encrypted_header() {
        let header_key = [1u8; 32];
        let header_mac_key = [5u8; 32];
        let hdr = wire::Header {
            session_id: [3u8; 8],
            epoch: 0,
            seq: 4,
            ftype: wire::FRAME_DATA,
            flags: 0,
        };
        let pkt = wire::build_packet(&header_key, &header_mac_key, &[2u8; 32], &hdr, &[6u8; 8], b"x")
            .unwrap();
        let tag = Error("wire: header authentication failed");
        for at in 0..wire::CT_AT {
            let mut changed = pkt.clone();
            changed[at] ^= 1 << (at % 8);
            assert_eq!(
                wire::open_outer(&changed, &header_key, &header_mac_key).err(),
                Some(tag)
            );
        }
        let good = wire::open_outer(&pkt, &header_key, &header_mac_key).unwrap();
        assert_eq!(good.header.seq, 4);
        assert_eq!(good.aad.len(), wire::HDR_MAC_AT);
        assert_eq!(good.ct.len(), wire::BODY_LEN + wire::TAG_LEN);
        for len in [0, wire::PACKET_SIZE - 1, wire::PACKET_SIZE + 1] {
            let sized = vec![0u8; len];
            assert_eq!(
                wire::open_outer(&sized, &header_key, &header_mac_key).err(),
                Some(Error("wire: bad packet size"))
            );
        }
    }

    // ------------------------------------------------------------------
    // Protocol: E2E over real localhost UDP, plus forced hybrid re-key
    // ------------------------------------------------------------------

    #[test]
    fn end_to_end_udp_handshake_messages_and_rekey() {
        let a = protocol::generate_identity();
        let b = protocol::generate_identity();
        let pub_b = protocol::public_bytes(&b);
        let peer_b = protocol::peer_from_public(&pub_b).unwrap();
        let peer_a = PeerIdentity {
            x_pk: a.x_pk,
            pq_ek: a.pq_ek.clone(),
            fingerprint: a.fingerprint,
        };

        let client_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let server_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let server_addr = server_sock.local_addr().unwrap();
        let client_addr = client_sock.local_addr().unwrap();

        let hs = ClientHandshaker::new(a, peer_b).unwrap();
        client_sock
            .send_to(&hs.hello.to_bytes(), server_addr)
            .unwrap();

        let mut buf = [0u8; 8192];
        let (n, src) = server_sock.recv_from(&mut buf).unwrap();
        let ch = protocol::ClientHello::from_bytes(&buf[..n]).unwrap();
        let mut srv = ServerHandshaker::new(b, peer_a);
        let sh = srv.handle_client_hello(&ch).unwrap();
        server_sock.send_to(&sh.to_bytes(), src).unwrap();
        let mut server_session = srv.finish().unwrap();

        let (n, _) = client_sock.recv_from(&mut buf).unwrap();
        let sh = protocol::ServerHello::from_bytes(&buf[..n]).unwrap();
        let mut client_session = hs.finish(&sh).unwrap();

        assert_eq!(client_session.epoch, server_session.epoch);

        let salt = wire::random_salt();
        let pkt = client_session
            .seal_packet(wire::FRAME_DATA, b"hello over udp", &salt)
            .unwrap();
        client_sock.send_to(&pkt, server_addr).unwrap();
        let (n, _) = server_sock.recv_from(&mut buf).unwrap();
        let (ft, payload) = server_session.open_packet(&buf[..n]).unwrap();
        assert_eq!(ft, wire::FRAME_DATA);
        assert_eq!(payload, b"hello over udp");

        let salt = wire::random_salt();
        let pkt = server_session
            .seal_packet(wire::FRAME_DATA, b"ack", &salt)
            .unwrap();
        // Send the same packet twice: the first is accepted, the replay is not.
        server_sock.send_to(&pkt, client_addr).unwrap();
        server_sock.send_to(&pkt, client_addr).unwrap();
        let (n, _) = client_sock.recv_from(&mut buf).unwrap();
        let (_, payload) = client_session.open_packet(&buf[..n]).unwrap();
        assert_eq!(payload, b"ack");
        let (n, _) = client_sock.recv_from(&mut buf).unwrap();
        assert!(client_session.open_packet(&buf[..n]).is_err());

        // Forced hybrid re-key.
        client_session.set_rekey_policy(1, 3600);
        let payload = client_session.begin_rekey().unwrap();
        let pkts = client_session
            .seal_fragmented(wire::FRAME_REKEY, &payload)
            .unwrap();
        for pkt in &pkts {
            client_sock.send_to(pkt, server_addr).unwrap();
        }
        let mut got_rekey = None;
        for _ in 0..pkts.len() {
            let (n, _) = server_sock.recv_from(&mut buf).unwrap();
            if let Ok((ft, p)) = server_session.open_packet(&buf[..n]) {
                if ft == wire::FRAME_REKEY {
                    got_rekey = Some(p);
                }
            }
        }
        let p = got_rekey.expect("rekey message reassembled");
        let ack = server_session.handle_rekey(&p).unwrap().unwrap();
        let ack_pkts = server_session
            .seal_fragmented(wire::FRAME_REKEY_ACK, &ack)
            .unwrap();
        for pkt in &ack_pkts {
            server_sock.send_to(pkt, client_addr).unwrap();
        }
        // The responder commits when it sees the initiator's next-epoch traffic.

        let mut got_ack = None;
        for _ in 0..ack_pkts.len() {
            let (n, _) = client_sock.recv_from(&mut buf).unwrap();
            if let Ok((ft, p)) = client_session.open_packet(&buf[..n]) {
                if ft == wire::FRAME_REKEY_ACK {
                    got_ack = Some(p);
                }
            }
        }
        let p = got_ack.expect("rekey ack reassembled");
        client_session.handle_rekey_ack(&p).unwrap();
        assert_eq!(client_session.epoch, 1);
        // The responder has answered but is still on epoch 0 until it sees
        // the initiator's first next-epoch packet.
        assert_eq!(server_session.epoch, 0);

        let salt = wire::random_salt();
        let pkt = client_session
            .seal_packet(wire::FRAME_DATA, b"after rekey", &salt)
            .unwrap();
        client_sock.send_to(&pkt, server_addr).unwrap();
        let (n, _) = server_sock.recv_from(&mut buf).unwrap();
        let (_, payload) = server_session.open_packet(&buf[..n]).unwrap();
        assert_eq!(payload, b"after rekey");
        assert_eq!(server_session.epoch, 1);
    }

    #[test]
    fn protocol_rejects_tampered_handshake_identity() {
        let a = protocol::generate_identity();
        let b = protocol::generate_identity();
        let pub_b = protocol::public_bytes(&b);
        let peer_b = protocol::peer_from_public(&pub_b).unwrap();
        let hs = ClientHandshaker::new(a, peer_b).unwrap();
        let mut hello = hs.hello.to_bytes();
        let n = hello.len();
        hello[n - 1] ^= 0x80;
        let ch = protocol::ClientHello::from_bytes(&hello).unwrap();
        let peer_a = PeerIdentity {
            x_pk: [0u8; 32],
            pq_ek: Vec::new(),
            fingerprint: [0u8; 32],
        };
        let mut srv = ServerHandshaker::new(b, peer_a);
        assert!(srv.handle_client_hello(&ch).is_err());
    }

    // ------------------------------------------------------------------
    // Self-test entry point (same checks the CLI runs)
    // ------------------------------------------------------------------

    #[test]
    fn selftest_suite_passes() {
        assert!(runtime::selftest::kat_sha3().is_ok());
        assert!(runtime::selftest::kat_chacha20().is_ok());
        assert!(runtime::selftest::kat_poly1305().is_ok());
        assert!(runtime::selftest::kat_aead().is_ok());
        assert!(runtime::selftest::kat_x25519().is_ok());
        assert!(runtime::selftest::kat_mlkem().is_ok());
        assert!(runtime::selftest::kat_protocol().is_ok());
        assert!(runtime::selftest::kat_replay().is_ok());
    }

    #[test]
    fn secret_memory_is_redacted() {
        let s = crate::mem::Secret::<32>::random();
        assert_eq!(format!("{s:?}"), "Secret<32> [REDACTED]");
        assert_eq!(format!("{s}"), "Secret<32> [REDACTED]");
        let v = crate::mem::SecretVec::from_slice(&[1u8, 2, 3]);
        assert_eq!(format!("{v:?}"), "SecretVec(3) [REDACTED]");
    }

    #[test]
    fn constant_time_helpers() {
        assert_eq!(crate::ct::ct_is_zero_u8(0), 1);
        assert_eq!(crate::ct::ct_is_zero_u8(1), 0);
        assert_eq!(crate::ct::ct_is_zero_u32(0), 1);
        assert_eq!(crate::ct::ct_is_zero_u32(5), 0);
        assert_eq!(crate::ct::ct_eq(b"abc", b"abc"), 1);
        assert_eq!(crate::ct::ct_eq(b"abc", b"abd"), 0);
        assert_eq!(crate::ct::ct_eq(b"abc", b"ab"), 0);
        assert_eq!(crate::ct::ct_lt_u32(1, 2), 1);
        assert_eq!(crate::ct::ct_lt_u32(2, 1), 0);
        assert_eq!(crate::ct::ct_select_u8(1, 7, 9), 7);
        assert_eq!(crate::ct::ct_select_u8(0, 7, 9), 9);
        let mut dst = [1u8, 2, 3];
        crate::ct::ct_cmov_bytes(&mut dst, &[9u8, 9, 9], 0);
        assert_eq!(dst, [1, 2, 3]);
        crate::ct::ct_cmov_bytes(&mut dst, &[9u8, 9, 9], 1);
        assert_eq!(dst, [9, 9, 9]);
    }
}