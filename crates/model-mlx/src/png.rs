//! An RGB8 PNG with one zlib-compressed, unfiltered scanline stream.
use std::{
    io,
    os::raw::{c_int, c_ulong},
};

#[link(name = "z")]
unsafe extern "C" {
    fn compressBound(source_len: c_ulong) -> c_ulong;
    fn compress2(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
        level: c_int,
    ) -> c_int;
    fn crc32(crc: c_ulong, bytes: *const u8, len: u32) -> c_ulong;
}

pub fn encode(width: u32, height: u32, pixels: &[f32]) -> io::Result<Vec<u8>> {
    encode_with_rounding(width, height, pixels, f32::round)
}

pub fn encode_with_rounding(
    width: u32,
    height: u32,
    pixels: &[f32],
    round: fn(f32) -> f32,
) -> io::Result<Vec<u8>> {
    let row = width as usize * 3;

    if pixels.len() != row * height as usize || pixels.iter().any(|pixel| !pixel.is_finite()) {
        return Err(io::Error::other("Model returned invalid RGB pixels"));
    }
    let mut scans = Vec::with_capacity((row + 1) * height as usize);
    for pixels in pixels.chunks_exact(row) {
        scans.push(0);
        scans.extend(
            pixels
                .iter()
                .map(|pixel| round(pixel.clamp(0.0, 1.0) * 255.0) as u8),
        );
    }
    // zlib computes an upper bound for a buffer of this length.
    let mut length = unsafe { compressBound(scans.len() as c_ulong) };
    let mut compressed = vec![0; length as usize];
    // Both pointers remain valid and initialized for the passed lengths.
    let status = unsafe {
        compress2(
            compressed.as_mut_ptr(),
            &mut length,
            scans.as_ptr(),
            scans.len() as c_ulong,
            6,
        )
    };
    if status != 0 {
        return Err(io::Error::other(format!(
            "PNG zlib compression failed ({status})"
        )));
    }
    compressed.truncate(length as usize);
    let mut output = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut output, b"IHDR", &header);
    chunk(&mut output, b"IDAT", &compressed);
    chunk(&mut output, b"IEND", &[]);
    Ok(output)
}

fn chunk(output: &mut Vec<u8>, kind: &[u8; 4], bytes: &[u8]) {
    output.extend((bytes.len() as u32).to_be_bytes());
    let start = output.len();
    output.extend(kind);
    output.extend(bytes);
    let content = &output[start..];
    // crc32 reads the chunk type and payload from this initialized slice.
    let crc = unsafe { crc32(0, content.as_ptr(), content.len() as u32) };
    output.extend((crc as u32).to_be_bytes());
}
