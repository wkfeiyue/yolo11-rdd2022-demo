"""根级 conftest：让 pytest 把仓库根目录加入 sys.path。

没有这个文件时，直接跑 `pytest` 会 import 不到 app 包
（`python -m pytest` 才侥幸能用）。空文件即可，别删。
"""
