"""可选：从官方源分段下载大型Windows CUDA wheel，校验SHA256后才安装。

只用于Python3.13/Windows x64；正常网络可直接使用setup.ps1。
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
import urllib.request

URL = 'https://download.pytorch.org/whl/cu118/torch-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl'
SHA256 = '3122e59a5fe4e9ee991e7ad4e7002afa549b2873e421759df6454f20f53a6c74'
SIZE = 2817175599
CHUNK = 16 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1] / '.wheels'


def download_part(index):
    start, end = index * CHUNK, min((index + 1) * CHUNK, SIZE) - 1
    path = ROOT / 'parts' / f'{index:04d}'
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return
    for attempt in range(5):
        try:
            request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError('服务器不支持分段下载，请改用pip直接下载')
                data = response.read()
            if len(data) != expected:
                raise RuntimeError('分段大小不正确')
            path.write_bytes(data)
            print(f'part {index + 1}/{(SIZE + CHUNK - 1)//CHUNK}', flush=True)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2)


def main():
    (ROOT / 'parts').mkdir(parents=True, exist_ok=True)
    count = (SIZE + CHUNK - 1) // CHUNK
    with ThreadPoolExecutor(max_workers=48) as pool:
        list(pool.map(download_part, range(count)))
    wheel = ROOT / 'torch-2.7.1+cu118-cp313-cp313-win_amd64.whl'
    digest = hashlib.sha256()
    with wheel.open('wb') as output:
        for index in range(count):
            data = (ROOT / 'parts' / f'{index:04d}').read_bytes()
            output.write(data)
            digest.update(data)
    if digest.hexdigest() != SHA256:
        raise RuntimeError('SHA256校验失败，禁止安装此文件')
    print(f'SHA256 OK: {wheel}', flush=True)


if __name__ == '__main__':
    main()
