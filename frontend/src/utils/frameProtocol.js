/**
 * Encode a JPEG Uint8Array with the 12-byte big-endian frame header:
 * [uint32 sequence_number (4B)][float64 timestamp_ms (8B)][jpeg_payload]
 */
export function encodeBinaryFrame(seq, timestampMs, jpegBytes) {
  const headerSize = 12;
  const payload = jpegBytes instanceof Uint8Array ? jpegBytes : new Uint8Array(jpegBytes);
  const buffer = new ArrayBuffer(headerSize + payload.byteLength);
  const view = new DataView(buffer);
  view.setUint32(0, seq >>> 0, false);
  view.setFloat64(4, timestampMs, false);
  new Uint8Array(buffer, headerSize).set(payload);
  return buffer;
}
