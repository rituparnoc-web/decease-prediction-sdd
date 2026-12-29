import hashlib

from src.file_utils import sha256_file


def test_sha256_file_handles_multiple_chunks(tmp_path) -> None:
    content = bytes(range(256)) * 4097
    path = tmp_path / "input.bin"
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()
