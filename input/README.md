# input/

把你想检测的图片放到这里（`.png` / `.jpg` / `.jpeg` / `.bmp` / `.tiff`），然后运行：

```bash
python detect.py
```

程序会自动检测 `input/` 下所有图片，生成异常热力图和叠加图，保存到 `output/detect/{时间戳}/`。

也可以直接指定路径：

```bash
python detect.py --path /path/to/your/image.png
python detect.py --path /path/to/folder/
```
