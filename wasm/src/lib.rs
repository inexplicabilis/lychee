//! C-ABI WebAssembly entrypoints for the Lychee runtime (zero-copy load + batched prefill).

mod json;
mod model;
mod quant;

use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::sync::Mutex;

use model::LycheeRuntime;

static MODELS: Mutex<Option<HashMap<i32, LycheeRuntime>>> = Mutex::new(None);
static NEXT_HANDLE: Mutex<i32> = Mutex::new(1);
static LAST_ERROR: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn set_error(msg: &str) {
    if let Ok(mut e) = LAST_ERROR.lock() {
        *e = msg.as_bytes().to_vec();
    }
}

#[no_mangle]
pub extern "C" fn lychee_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let layout = match Layout::from_size_align(size, 8) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn lychee_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, 8) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// Allocate a Vec<u8> buffer that can be filled in streaming chunks from JS and handed
/// to `lychee_load_owned` with ZERO second memory copy (critical for mobile phones!).
#[no_mangle]
pub extern "C" fn lychee_alloc_owned(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let mut v = Vec::<u8>::with_capacity(size);
    unsafe { v.set_len(size); }
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

#[no_mangle]
pub extern "C" fn lychee_free_owned(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, size, size);
    }
}

/// Zero-copy model load: takes ownership of a buffer allocated by `lychee_alloc_owned`.
/// Do NOT call `lychee_free_owned` after calling this (whether it succeeds or fails).
#[no_mangle]
pub extern "C" fn lychee_load_owned(ptr: *mut u8, len: usize, max_seq_len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        set_error("Null or empty .lychee buffer");
        return -1;
    }
    let data = unsafe { Vec::from_raw_parts(ptr, len, len) };
    match LycheeRuntime::from_bytes(data, if max_seq_len == 0 { 2048 } else { max_seq_len }) {
        Ok(rt) => {
            let mut next = NEXT_HANDLE.lock().unwrap();
            let handle = *next;
            *next += 1;
            let mut guard = MODELS.lock().unwrap();
            let map = guard.get_or_insert_with(HashMap::new);
            map.insert(handle, rt);
            handle
        }
        Err(err) => {
            set_error(&err);
            -1
        }
    }
}

/// Backwards-compatible copy load (copies from ptr, caller still frees ptr).
#[no_mangle]
pub extern "C" fn lychee_load(ptr: *const u8, len: usize, max_seq_len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        set_error("Null or empty .lychee buffer");
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let data = slice.to_vec();
    match LycheeRuntime::from_bytes(data, if max_seq_len == 0 { 2048 } else { max_seq_len }) {
        Ok(rt) => {
            let mut next = NEXT_HANDLE.lock().unwrap();
            let handle = *next;
            *next += 1;
            let mut guard = MODELS.lock().unwrap();
            let map = guard.get_or_insert_with(HashMap::new);
            map.insert(handle, rt);
            handle
        }
        Err(err) => {
            set_error(&err);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_unload(handle: i32) {
    if let Ok(mut guard) = MODELS.lock() {
        if let Some(map) = guard.as_mut() {
            map.remove(&handle);
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_reset(handle: i32) {
    if let Ok(mut guard) = MODELS.lock() {
        if let Some(rt) = guard.as_mut().and_then(|m| m.get_mut(&handle)) {
            rt.reset();
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_truncate(handle: i32, new_pos: u32) {
    if let Ok(mut guard) = MODELS.lock() {
        if let Some(rt) = guard.as_mut().and_then(|m| m.get_mut(&handle)) {
            rt.truncate_pos(new_pos as usize);
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_get_metadata_ptr(handle: i32) -> *const u8 {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.metadata_json.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn lychee_get_metadata_len(handle: i32) -> usize {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.metadata_json.len())
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn lychee_get_tokenizer_ptr(handle: i32) -> *const u8 {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.tokenizer_json.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn lychee_get_tokenizer_len(handle: i32) -> usize {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.tokenizer_json.len())
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn lychee_forward_token(handle: i32, token_id: u32) -> i32 {
    let mut guard = MODELS.lock().unwrap();
    let rt = match guard.as_mut().and_then(|m| m.get_mut(&handle)) {
        Some(r) => r,
        None => {
            set_error("Invalid model handle");
            return -1;
        }
    };
    match rt.forward_token(token_id) {
        Ok(()) => 0,
        Err(err) => {
            set_error(&err);
            -2
        }
    }
}

/// Fast prompt prefill: runs `forward_token_opts(..., compute_logits=false)` on all tokens
/// except the final one (skips the expensive LM head matvec on N-1 tokens!).
#[no_mangle]
pub extern "C" fn lychee_forward_tokens(handle: i32, ptr: *const u32, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let mut guard = MODELS.lock().unwrap();
    let rt = match guard.as_mut().and_then(|m| m.get_mut(&handle)) {
        Some(r) => r,
        None => {
            set_error("Invalid model handle");
            return -1;
        }
    };
    match rt.forward_tokens(slice) {
        Ok(()) => 0,
        Err(err) => {
            set_error(&err);
            -2
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_forward_token_no_logits(handle: i32, token_id: u32) -> i32 {
    let mut guard = MODELS.lock().unwrap();
    let rt = match guard.as_mut().and_then(|m| m.get_mut(&handle)) {
        Some(r) => r,
        None => {
            set_error("Invalid model handle");
            return -1;
        }
    };
    match rt.forward_token_opts(token_id, false) {
        Ok(()) => 0,
        Err(err) => {
            set_error(&err);
            -2
        }
    }
}

#[no_mangle]
pub extern "C" fn lychee_get_logits_ptr(handle: i32) -> *const f32 {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.logits.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn lychee_get_logits_len(handle: i32) -> usize {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.logits.len())
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn lychee_sample_next(
    handle: i32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    repeat_penalty: f32,
    seed: u64,
) -> i32 {
    let mut guard = MODELS.lock().unwrap();
    let rt = match guard.as_mut().and_then(|m| m.get_mut(&handle)) {
        Some(r) => r,
        None => {
            set_error("Invalid model handle");
            return -1;
        }
    };
    rt.sample_next(temperature, top_k, top_p, repeat_penalty, seed) as i32
}

#[no_mangle]
pub extern "C" fn lychee_get_pos(handle: i32) -> u32 {
    let guard = MODELS.lock().unwrap();
    guard
        .as_ref()
        .and_then(|m| m.get(&handle))
        .map(|rt| rt.pos as u32)
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn lychee_is_simd() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        1
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        0
    }
}

#[no_mangle]
pub extern "C" fn lychee_last_error_ptr() -> *const u8 {
    let guard = LAST_ERROR.lock().unwrap();
    guard.as_ptr()
}

#[no_mangle]
pub extern "C" fn lychee_last_error_len() -> usize {
    let guard = LAST_ERROR.lock().unwrap();
    guard.len()
}
