//! Where an unlocked vault's data key is held: a memory page of its own for each key.
//!
//! The page never moves, so no old copy of the key is left behind in freed memory, and nothing
//! else is on it, so giving up one key's lock cannot take another's with it (locks on a page do
//! not add up). The system is asked to keep the page out of swap, and on Linux out of core dumps
//! too. It may refuse; the key is then held all the same, and [`HeldKey::protection`] says so.
//! Without a page of its own the key is held on the heap, with neither protection.

use std::ptr::NonNull;
use std::sync::atomic::{compiler_fence, Ordering};

use super::KeyProtection;

type Key = [u8; 32];

pub(super) struct HeldKey {
    place: Place,
    protection: KeyProtection,
}

enum Place {
    /// From the system rather than the allocator: giving it back ends the lock and everything else
    /// asked for it, and changes nothing about memory the host program uses.
    Page {
        key: NonNull<Key>,
        /// The process that asked for the lock. A child made by `fork` does not inherit it.
        process: u32,
    },
    /// The system gave no page, or has none to give (the browser).
    Heap(Box<Key>),
}

// SAFETY: the page belongs to this value alone, and any thread may read it or give it back.
unsafe impl Send for HeldKey {}

impl HeldKey {
    pub(super) fn new(key: &Key) -> HeldKey {
        let page = system::take_page();
        #[cfg(test)]
        let page = tests::unless_refused(page);
        let Some(page) = page else {
            return HeldKey {
                place: Place::Heap(Box::new(*key)),
                protection: KeyProtection {
                    locked_in_memory: false,
                    left_out_of_core_dumps: false,
                },
            };
        };

        let protection = KeyProtection {
            locked_in_memory: system::lock(page),
            left_out_of_core_dumps: system::leave_out_of_core_dumps(page),
        };
        #[cfg(test)]
        let protection = tests::less_what_is_refused(page, protection);
        // Written only once the page is as protected as it is going to be.
        // SAFETY: the page is ours, writable, and larger than a key.
        unsafe { page.write(*key) };
        HeldKey {
            place: Place::Page {
                key: page,
                process: std::process::id(),
            },
            protection,
        }
    }

    pub(super) fn key(&self) -> &Key {
        match &self.place {
            // SAFETY: `new` wrote a key here, and the page is ours until `drop`.
            Place::Page { key, .. } => unsafe { key.as_ref() },
            Place::Heap(key) => key,
        }
    }

    pub(super) fn protection(&self) -> KeyProtection {
        match self.place {
            // Asked only for a page: the browser has none, and no process id either.
            Place::Page { process, .. } if process != std::process::id() => KeyProtection {
                locked_in_memory: false,
                // A child does inherit this one.
                ..self.protection
            },
            _ => self.protection,
        }
    }
}

impl Drop for HeldKey {
    /// Overwritten first, while the page is still locked.
    fn drop(&mut self) {
        let key: *mut Key = match &mut self.place {
            Place::Page { key, .. } => key.as_ptr(),
            Place::Heap(key) => &mut **key,
        };
        // Volatile, because the compiler may leave out a plain write to memory that is freed next.
        // SAFETY: the key's own place, which nothing else can reach during `drop`.
        unsafe { key.write_volatile([0; 32]) };
        compiler_fence(Ordering::SeqCst);
        #[cfg(test)]
        tests::given_up(self.key());

        if let Place::Page { key, .. } = self.place {
            system::give_back(key);
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod system {
    use std::ptr::{null_mut, NonNull};

    use super::Key;

    // The system rounds this up to a whole page, in every call below.
    const SIZE: usize = std::mem::size_of::<Key>();

    pub(super) fn take_page() -> Option<NonNull<Key>> {
        // SAFETY: a new private mapping at an address the system picks.
        let page = unsafe {
            libc::mmap(
                null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if page == libc::MAP_FAILED {
            return None;
        }
        NonNull::new(page.cast())
    }

    pub(super) fn lock(page: NonNull<Key>) -> bool {
        // SAFETY: a page from `take_page`; locking does not change its contents.
        unsafe { libc::mlock(page.as_ptr().cast(), SIZE) == 0 }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn leave_out_of_core_dumps(page: NonNull<Key>) -> bool {
        // SAFETY: a page from `take_page`; this advice does not change its contents.
        unsafe { libc::madvise(page.as_ptr().cast(), SIZE, libc::MADV_DONTDUMP) == 0 }
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn leave_out_of_core_dumps(_page: NonNull<Key>) -> bool {
        false
    }

    /// Unmapping ends the lock too.
    pub(super) fn give_back(page: NonNull<Key>) {
        // SAFETY: a page from `take_page`, not used again.
        unsafe { libc::munmap(page.as_ptr().cast(), SIZE) };
    }
}

#[cfg(windows)]
mod system {
    use std::ffi::c_void;
    use std::ptr::{null, NonNull};

    use super::Key;

    // Four calls, so declared here instead of taking a crate for them.
    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(address: *const c_void, size: usize, kind: u32, access: u32)
            -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        fn VirtualLock(address: *const c_void, size: usize) -> i32;
        fn VirtualUnlock(address: *const c_void, size: usize) -> i32;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;

    // The system rounds this up to a whole page.
    const SIZE: usize = std::mem::size_of::<Key>();

    pub(super) fn take_page() -> Option<NonNull<Key>> {
        // SAFETY: a new allocation at an address the system picks.
        let page = unsafe { VirtualAlloc(null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        NonNull::new(page.cast())
    }

    pub(super) fn lock(page: NonNull<Key>) -> bool {
        // SAFETY: a page from `take_page`; locking does not change its contents.
        unsafe { VirtualLock(page.as_ptr().cast(), SIZE) != 0 }
    }

    /// `WerRegisterExcludedMemoryBlock` covers only Windows' own error reports.
    pub(super) fn leave_out_of_core_dumps(_page: NonNull<Key>) -> bool {
        false
    }

    pub(super) fn give_back(page: NonNull<Key>) {
        // SAFETY: a page from `take_page`, not used again. Unlocking one that is not locked only
        // fails, and a release takes the size 0.
        unsafe {
            VirtualUnlock(page.as_ptr().cast(), SIZE);
            VirtualFree(page.as_ptr().cast(), 0, MEM_RELEASE);
        }
    }
}

/// Any other system: nothing is asked for and nothing is promised.
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod system {
    use std::ptr::NonNull;

    use super::Key;

    pub(super) fn take_page() -> Option<NonNull<Key>> {
        None
    }

    pub(super) fn lock(_page: NonNull<Key>) -> bool {
        false
    }

    pub(super) fn leave_out_of_core_dumps(_page: NonNull<Key>) -> bool {
        false
    }

    pub(super) fn give_back(_page: NonNull<Key>) {}
}

#[cfg(test)]
mod tests;
