use std::sync::atomic::AtomicBool;
use tokito_spice::{import_libraries, run_with_progress, Phase, Stop};

const MAX_INPUT_BYTES: usize = 16 * 1024;

fn parse_deck(deck: &str) {
    let result = run_with_progress(deck, &AtomicBool::new(false), |progress| {
        match progress.phase {
            Phase::Read | Phase::Expand | Phase::Bind => Ok(()),
            _ => Err(Stop::Cancelled),
        }
    });
    assert!(
        result.is_err(),
        "simulation completed past the parser boundary"
    );
}

fn parse_libraries(input: &str) {
    // The deck is followed by up to eight basename/body pairs.
    let mut fields = input.split('\0');
    let deck = fields.next().unwrap_or_default();
    let mut files = Vec::new();
    for _ in 0..8 {
        let (Some(name), Some(body)) = (fields.next(), fields.next()) else {
            break;
        };
        files.push((name.to_owned(), body.to_owned()));
    }
    if let Ok(Some(expanded)) = import_libraries(deck, &files) {
        assert!(expanded.len() <= tokito_spice::MAX_DECK_BYTES);
        parse_deck(&expanded);
    }
}

/// # Safety
/// For nonzero sizes, libFuzzer supplies that many readable bytes for the
/// duration of the callback.
#[no_mangle]
pub unsafe extern "C" fn LLVMFuzzerTestOneInput(data: *const u8, size: usize) -> i32 {
    if size == 0 || size > MAX_INPUT_BYTES {
        return 0;
    }
    // SAFETY: The callback contract guarantees a live, immutable input buffer.
    let bytes = unsafe { std::slice::from_raw_parts(data, size) };
    let Ok(input) = std::str::from_utf8(bytes) else {
        return 0;
    };
    match env!("FUZZ_TARGET") {
        "deck" => parse_deck(input),
        "libraries" => parse_libraries(input),
        _ => unreachable!(),
    }
    0
}
