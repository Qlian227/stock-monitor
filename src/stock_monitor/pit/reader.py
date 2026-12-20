"""限制公开 PDF 和表格的解包范围，子进程不接触模型配置、服务数据和用户目录。"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_WORKER = r"""
import io,json,sys,resource,warnings,re,zipfile
resource.setrlimit(resource.RLIMIT_CPU,(40,41) if sys.argv[3]=="300" else (10,11))
if sys.platform=="linux":
    resource.setrlimit(resource.RLIMIT_AS,(600*1024*1024,600*1024*1024))
sys.path.insert(0,sys.argv[1])
blob=sys.stdin.buffer.read(24000001)
if len(blob)>24000000:
    raise ValueError()
if sys.argv[2]=='pypdf':
    from pypdf import PdfReader
    if not blob.startswith(b"%PDF-"):
        raise ValueError()
    pdf=PdfReader(io.BytesIO(blob),strict=True)
    if pdf.is_encrypted or len(pdf.pages)>1200:
        raise ValueError()
    texts=[page.extract_text()[:22000] for page in pdf.pages[:int(sys.argv[3])]]
    print(json.dumps(texts,ensure_ascii=False))
else:
    import openpyxl
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if len(z.filelist)>250 or sum(i.file_size for i in z.filelist)>50000000:
            raise ValueError()
    x=openpyxl.load_workbook(io.BytesIO(blob),read_only=True,data_only=True,keep_links=False)
    sheets=x.worksheets
    if len(sheets)>8:
        raise ValueError()
    table={}
    for sheet in sheets:
        if (sheet.max_row or 0)>12500 or (sheet.max_column or 0)>64:
            raise ValueError()
        sheet.reset_dimensions()  # 深交所文件虽标 A1:A1，实际含两千余行
        rows=[]
        for i,row in enumerate(sheet.iter_rows(values_only=True,max_col=20)):
            if i>=12500:
                raise ValueError()
            rows.append([str(cell)[:150].strip() if cell is not None else "" for cell in row])
        table[sheet.title]=rows
    print(json.dumps(table,ensure_ascii=False))
"""


def decode(body, *, pages=0):
    if type(pages) is not int or not (0 <= pages <= 12 or pages == 300) or not 0 < len(body) <= 24_000_000:
        raise ValueError("文件或页数越界")
    package = "pypdf" if pages else "openpyxl"
    spec = importlib.util.find_spec(package)
    if spec is None:
        raise RuntimeError("缺少文档解析依赖")
    try:
        p = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                _WORKER,
                str(Path(spec.origin).parents[1]),
                package,
                str(pages),
            ],
            cwd="/",
            env={},
            timeout=52 if pages == 300 else 15,
            input=body,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("受限文档读取失败") from exc
    if len(p.stdout) > 12_000_000:
        raise ValueError("解包结果过大")
    return json.loads(p.stdout)
