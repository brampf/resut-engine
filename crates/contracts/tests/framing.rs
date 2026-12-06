use std::io::{Cursor, ErrorKind};

use resut_contracts::framing::{EVENT_BYTES, REQUEST_BYTES, read_frame, write_frame};

#[test]
fn frame_bytes_and_consecutive_frames() {
    let mut wire = Vec::new();
    write_frame(&mut wire, b"{}", REQUEST_BYTES).unwrap();
    write_frame(&mut wire, b"{\"text\":\"a\\nb\"}", EVENT_BYTES).unwrap();
    assert_eq!(&wire[..6], b"\x00\x00\x00\x02{}");

    let mut reader = Cursor::new(wire);
    assert_eq!(
        read_frame(&mut reader, REQUEST_BYTES).unwrap().as_deref(),
        Some(b"{}".as_slice())
    );
    assert_eq!(
        read_frame(&mut reader, EVENT_BYTES).unwrap().as_deref(),
        Some(b"{\"text\":\"a\\nb\"}".as_slice())
    );
    assert_eq!(read_frame(&mut reader, EVENT_BYTES).unwrap(), None);
}

#[test]
fn invalid_length_stops_before_reading_or_writing_payload() {
    for size in [0, REQUEST_BYTES + 1, u32::MAX] {
        let mut bytes = size.to_be_bytes().to_vec();
        bytes.extend_from_slice(b"never read");
        let mut reader = Cursor::new(bytes);
        assert_eq!(
            read_frame(&mut reader, REQUEST_BYTES).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(reader.position(), 4);
    }

    let mut wire = Vec::new();
    assert_eq!(
        write_frame(&mut wire, b"", REQUEST_BYTES)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidData
    );
    assert_eq!(
        write_frame(&mut wire, b"{}", 1).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    assert!(wire.is_empty());

    let payload = vec![b'x'; REQUEST_BYTES as usize];
    write_frame(&mut wire, &payload, REQUEST_BYTES).unwrap();
    assert_eq!(
        read_frame(&mut wire.as_slice(), REQUEST_BYTES).unwrap(),
        Some(payload)
    );
}

#[test]
fn reports_truncated_prefix_and_payload() {
    for mut bytes in [b"\x00\x00".as_slice(), b"\x00\x00\x00\x02{".as_slice()] {
        assert_eq!(
            read_frame(&mut bytes, REQUEST_BYTES).unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );
    }
}
