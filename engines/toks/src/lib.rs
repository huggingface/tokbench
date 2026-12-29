use tokbench_core::{Build, Engine, Model, Unsupported};

#[cfg(toks_available)]
use tokbench_core::{unsupported, Class, Ids, Info};

#[cfg(not(toks_available))]
pub struct Adapter;

#[cfg(not(toks_available))]
impl Build for Adapter {
    fn build(_model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        Err(Unsupported(
            "toks not vendored: run `bash engines/toks/scripts/vendor_toks.sh` to fetch the \
             pinned release and build engines/toks/vendor/lib/libtoks.a"
                .into(),
        ))
    }
}

#[cfg(toks_available)]
mod ffi {
    use std::os::raw::{c_char, c_void};

    pub enum Ctx {}
    pub enum Par {}

    #[repr(C)]
    pub struct Diag {
        pub code: i64,
        pub what: [c_char; 248],
    }

    #[repr(C)]
    pub struct LoadOpts {
        pub size: u32,
        pub tier: u32,
        pub flags: u32,
        pub rsv: u32,
        pub diag: *mut Diag,
    }

    #[repr(C)]
    pub struct ParItem {
        pub text: *const c_void,
        pub len: u64,
        pub out: *mut u32,
        pub cap: u64,
        pub n: i64,
    }

    pub const NO_POSTPROCESS: u32 = 4;

    unsafe extern "C" {
        pub fn toks_load(out: *mut *mut Ctx, path: *const c_char, opts: *const LoadOpts) -> i64;
        pub fn toks_unload(ctx: *mut Ctx);
        pub fn toks_scratch_bytes(ctx: *const Ctx, max_len: u64, flags: u32) -> u64;
        pub fn toks_scratch_init(ctx: *const Ctx, scr: *mut c_void, bytes: u64, flags: u32) -> i64;
        pub fn toks_encode_bound(ctx: *const Ctx, len: u64) -> u64;
        pub fn toks_encode(
            ctx: *const Ctx,
            text: *const c_void,
            len: u64,
            flags: u32,
            out: *mut u32,
            cap: u64,
            scr: *mut c_void,
        ) -> i64;
        pub fn toks_decode(
            ctx: *const Ctx,
            ids: *const u32,
            n: u64,
            flags: u32,
            out: *mut u8,
            cap: u64,
        ) -> i64;
        pub fn toks_par_create(
            out: *mut *mut Par,
            ctx: *const Ctx,
            n_threads: u32,
            scratch_flags: u32,
        ) -> i64;
        pub fn toks_par_destroy(par: *mut Par);
        pub fn toks_par_encode_batch(
            par: *mut Par,
            items: *mut ParItem,
            n_items: u64,
            flags: u32,
        ) -> i64;
    }
}

#[cfg(toks_available)]
const MIN_SCRATCH_TEXT: usize = 64 * 1024;

#[cfg(toks_available)]
pub struct Adapter {
    ctx: *mut ffi::Ctx,
    scratch: Vec<u8>,
    scratch_text: usize,
    par: *mut ffi::Par,
    items: Vec<ffi::ParItem>,
    batch: Vec<u32>,
}

#[cfg(toks_available)]
unsafe impl Send for Adapter {}

#[cfg(toks_available)]
impl Build for Adapter {
    fn build(model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        let path = model.tokenizer_json();
        if !path.exists() {
            return Err(Unsupported(format!(
                "no tokenizer.json in {}",
                model.dir.display()
            )));
        }
        let cpath = std::ffi::CString::new(path.to_string_lossy().into_owned())
            .map_err(|_| Unsupported("tokenizer path contains a NUL byte".into()))?;
        let mut diag = ffi::Diag {
            code: 0,
            what: [0; 248],
        };
        let opts = ffi::LoadOpts {
            size: std::mem::size_of::<ffi::LoadOpts>() as u32,
            tier: 0,
            flags: 0,
            rsv: 0,
            diag: &mut diag,
        };
        let mut ctx: *mut ffi::Ctx = std::ptr::null_mut();
        let rc = unsafe { ffi::toks_load(&mut ctx, cpath.as_ptr(), &opts) };
        if rc != 0 || ctx.is_null() {
            let what = unsafe { std::ffi::CStr::from_ptr(diag.what.as_ptr()) };
            return Err(Unsupported(format!(
                "toks refuses this config ({rc}): {}",
                what.to_string_lossy()
            )));
        }
        let mut adapter = Adapter {
            ctx,
            scratch: Vec::new(),
            scratch_text: 0,
            par: std::ptr::null_mut(),
            items: Vec::new(),
            batch: Vec::new(),
        };
        if !adapter.fit(MIN_SCRATCH_TEXT) {
            return Err(Unsupported("toks scratch init failed".into()));
        }
        Ok(Box::new(adapter))
    }

    fn build_with_cache_capacity(
        model: &Model,
        cache_capacity: Option<usize>,
    ) -> Result<Box<dyn Engine>, Unsupported> {
        match cache_capacity {
            None => Self::build(model),
            Some(_) => Err(Unsupported(
                "--cache-capacity counts tokenizers v1 cache entries; toks sizes its BPE piece \
                 caches in MiB (TOKS_SCRATCH_CACHE_MIB), so no capacity maps across"
                    .into(),
            )),
        }
    }

    fn build_without_cache(_model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        Err(Unsupported(
            "toks can turn its segment memo off (TOKS_SCRATCH_MEMO_MIB(0)), but its BPE piece \
             cache has no off switch, so there is no cache-free toks to measure"
                .into(),
        ))
    }
}

#[cfg(toks_available)]
impl Adapter {
    fn fit(&mut self, len: usize) -> bool {
        if len <= self.scratch_text {
            return true;
        }
        let want = len.max(MIN_SCRATCH_TEXT).next_power_of_two();
        let bytes = unsafe { ffi::toks_scratch_bytes(self.ctx, want as u64, 0) };
        self.scratch = vec![0u8; bytes as usize];
        self.scratch_text = 0;
        let rc =
            unsafe { ffi::toks_scratch_init(self.ctx, self.scratch.as_mut_ptr().cast(), bytes, 0) };
        if rc != 0 {
            return false;
        }
        self.scratch_text = want;
        true
    }

    fn drop_par(&mut self) {
        if !self.par.is_null() {
            unsafe { ffi::toks_par_destroy(self.par) };
            self.par = std::ptr::null_mut();
        }
    }
}

#[cfg(toks_available)]
impl Engine for Adapter {
    fn info(&self) -> Info {
        Info {
            name: "toks",
            version: env!("TOKBENCH_TOKS_VERSION"),
            lang: "c",
            class: Class::Cffi,
            url: "https://github.com/actual-computer/toks",
            also_computes: "",
            internally_parallel: !self.par.is_null(),
        }
    }

    fn encode(&mut self, text: &str, out: &mut Ids) {
        if !self.fit(text.len()) {
            return;
        }
        let cap = unsafe { ffi::toks_encode_bound(self.ctx, text.len() as u64) } as usize;
        out.reserve(cap);
        let base = out.len();
        let n = unsafe {
            ffi::toks_encode(
                self.ctx,
                text.as_ptr().cast(),
                text.len() as u64,
                ffi::NO_POSTPROCESS,
                out.as_mut_ptr().add(base),
                cap as u64,
                self.scratch.as_mut_ptr().cast(),
            )
        };
        if n >= 0 && n as usize <= cap {
            unsafe { out.set_len(base + n as usize) };
        }
    }

    fn has_native_batch(&self) -> bool {
        true
    }

    fn set_threads(&mut self, threads: usize) -> bool {
        if threads == 0 {
            return false;
        }
        self.drop_par();
        if threads == 1 {
            return true;
        }
        let mut par: *mut ffi::Par = std::ptr::null_mut();
        let rc = unsafe { ffi::toks_par_create(&mut par, self.ctx, threads as u32, 0) };
        if rc != 0 || par.is_null() {
            return false;
        }
        self.par = par;
        true
    }

    fn encode_batch(&mut self, texts: &[&str], out: &mut Ids) {
        if self.par.is_null() {
            for text in texts {
                self.encode(text, out);
            }
            return;
        }
        let caps: Vec<usize> = texts
            .iter()
            .map(|t| unsafe { ffi::toks_encode_bound(self.ctx, t.len() as u64) } as usize)
            .collect();
        self.batch.clear();
        self.batch.reserve(caps.iter().sum());
        self.items.clear();
        let mut offset = 0;
        for (text, &cap) in texts.iter().zip(&caps) {
            self.items.push(ffi::ParItem {
                text: text.as_ptr().cast(),
                len: text.len() as u64,
                out: unsafe { self.batch.as_mut_ptr().add(offset) },
                cap: cap as u64,
                n: 0,
            });
            offset += cap;
        }
        let rc = unsafe {
            ffi::toks_par_encode_batch(
                self.par,
                self.items.as_mut_ptr(),
                self.items.len() as u64,
                ffi::NO_POSTPROCESS,
            )
        };
        if rc != 0 {
            return;
        }
        for (item, &cap) in self.items.iter().zip(&caps) {
            if item.n >= 0 && item.n as usize <= cap {
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(item.out, item.n as usize)
                });
            }
        }
    }

    fn decode(&mut self, ids: &[u32], out: &mut String) -> Result<(), Unsupported> {
        let bytes = unsafe { out.as_mut_vec() };
        let base = bytes.len();
        let mut cap = ids.len() * 4 + 16;
        loop {
            bytes.reserve(cap);
            let n = unsafe {
                ffi::toks_decode(
                    self.ctx,
                    ids.as_ptr(),
                    ids.len() as u64,
                    0,
                    bytes.as_mut_ptr().add(base),
                    cap as u64,
                )
            };
            if n < 0 {
                return unsupported(format!("toks_decode failed ({n})"));
            }
            if n as usize <= cap {
                unsafe { bytes.set_len(base + n as usize) };
                break;
            }
            cap = n as usize;
        }
        if std::str::from_utf8(&bytes[base..]).is_err() {
            bytes.truncate(base);
            return unsupported("toks_decode produced invalid UTF-8");
        }
        Ok(())
    }
}

#[cfg(toks_available)]
impl Drop for Adapter {
    fn drop(&mut self) {
        self.drop_par();
        unsafe { ffi::toks_unload(self.ctx) };
    }
}
