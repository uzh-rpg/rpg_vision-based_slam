"""List a remote zip archive or extract one member, using HTTP range requests.

    python3 remote_zip.py <url> <size>                    list members
    python3 remote_zip.py <url> <size> <member> <outfile> stream one member to outfile

Only the bytes of the central directory and of the requested member are downloaded.
"""
import io
import sys
import urllib.request
import zipfile


class RangeReader(io.RawIOBase):
    """Seekable read-only file object backed by HTTP range requests."""

    def __init__(self, url, size):
        super().__init__()
        self.url = url
        self.size = size
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b''
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={
            'User-Agent': 'Mozilla/5.0', 'Range': 'bytes=%d-%d' % (self.pos, end)})
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec B310 (https URL given by the caller)
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    url, size = sys.argv[1], int(sys.argv[2])
    archive = zipfile.ZipFile(io.BufferedReader(RangeReader(url, size), buffer_size=8 << 20))
    if len(sys.argv) < 4:
        for info in archive.infolist():
            print(info.filename, info.file_size, info.compress_type)
        return
    with archive.open(sys.argv[3]) as src, open(sys.argv[4], 'wb') as dst:
        while True:
            chunk = src.read(16 << 20)
            if not chunk:
                break
            dst.write(chunk)


if __name__ == '__main__':
    main()
