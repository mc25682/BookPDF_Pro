"""运行 python -m unittest，测试无需用户文件。"""

import unittest
import tempfile
import zipfile
from pathlib import Path
import numpy as np

try:
    import fitz
except ImportError:
    fitz = None

import bookpdf as b


class TestBook(unittest.TestCase):
    def test_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "图.zip"
            with zipfile.ZipFile(path, "w") as z:
                for i in (10, 2, 1):
                    z.writestr(f"图{i}.png", str(i))
            self.assertEqual(
                [p.read_text() for p, _ in b.unpack(path, root)], ["1", "2", "10"]
            )

    def test_pack_gray_bpc(self):
        # 奇数宽度校验行字节对齐
        gray = np.array([[0, 128, 255], [255, 64, 0]], dtype=np.uint8)
        packed4, w4, h4 = b.pack_gray_bpc(gray, 4)
        self.assertEqual((w4, h4), (3, 2))
        self.assertEqual(len(packed4), 2 * ((3 + 1) // 2))

        packed2, w2, h2 = b.pack_gray_bpc(gray, 2)
        self.assertEqual((w2, h2), (3, 2))
        self.assertEqual(len(packed2), 2 * ((3 + 3) // 4))

    def test_gentle_whiten_gray(self):
        # 浅灰纸底 + 深灰字迹，净白后纸底应接近 255 且文字保持灰阶
        img = np.full((120, 120), 235, dtype=np.uint8)
        img[40:60, 40:80] = 60
        out = b.gentle_whiten_gray(img)
        self.assertGreaterEqual(int(out[10, 10]), 250)
        self.assertLess(int(out[50, 60]), 90)

    @unittest.skipIf(fitz is None, "当前环境未安装 PyMuPDF")
    def test_titles(self):
        d = fitz.open()
        ref = b.font(d)
        for page in [
            ["目录", "案例7 /63", "聚焦民生/99", "——某县教育资源", "专项审计调查项目"],
            ["案例7", "“绝对权力”的粮食储备库主任", "案例分析"],
            ["聚焦民生", "某县教育资源专项审计调查项目"],
        ]:
            p = d.new_page()
            rows = []
            for i, t in enumerate(page):
                y = 105 + i * 23
                rows.append(
                    [
                        [
                            [30, y],
                            [30 + len(t) * 12, y],
                            [30 + len(t) * 12, y + 16],
                            [30, y + 16],
                        ],
                        t,
                        1,
                    ]
                )
            b.write(p, rows, ref)
        rows = b.draft(d, "1")
        self.assertEqual(rows[1][2], "“绝对权力”的粮食储备库主任")
        self.assertEqual(rows[2][2], "某县教育资源专项审计调查项目")
        b.apply(d, rows)
        with fitz.open(stream=d.tobytes(), filetype="pdf") as doc:
            self.assertEqual([r[2] for r in doc.get_toc()], [1, 2, 3])
            self.assertEqual(len(doc[0].get_links()), 2)
            self.assertTrue(doc[1].search_for("绝对权力"))


if __name__ == "__main__":
    unittest.main()
