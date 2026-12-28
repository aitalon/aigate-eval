# Run inside the dataset directory. Downloads only pinned open-source packages and model weights.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path '.runtime\Scripts\python.exe')) {
    uv venv --python 3.12 .runtime
    if ($LASTEXITCODE) { throw 'Could not create runtime' }
}
$py=Join-Path $PSScriptRoot '.runtime\Scripts\python.exe'
# Avoid installing conflicting OpenCV wheels into the same environment.
uv pip install --python $py --no-deps -r requirements.lock
if ($LASTEXITCODE) { throw 'Could not install Python dependencies' }
$null=New-Item -ItemType Directory -Force -Path 'models'
$models=@(
    @('eng.traineddata','https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata','7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2'),
    @('rus.traineddata','https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata','e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225'),
    @('cyrillic_PP-OCRv5_rec_mobile.onnx','https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv5/rec/cyrillic_PP-OCRv5_rec_mobile.onnx','90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711')
)
foreach ($item in $models) {
    $target=Join-Path 'models' $item[0]
    if (!(Test-Path $target)) {
        Invoke-WebRequest -Uri $item[1] -OutFile "$target.part" -TimeoutSec 600
        if ((Get-FileHash "$target.part").Hash -ne $item[2]) { throw "Bad checksum $target.part" }
        Move-Item -LiteralPath "$target.part" -Destination $target
    }
    if ((Get-FileHash $target).Hash -ne $item[2]) { throw "Bad checksum $target" }
}
& $py -B -c 'import cv2, numpy, PIL, rapidocr, onnxruntime, psutil, rapidfuzz, orjson'
if ($LASTEXITCODE) { throw 'Missing OCR dependency' }
wsl.exe -d Ubuntu --exec python3 -c "from ctypes.util import find_library; assert find_library('tesseract') and find_library('lept')"
if ($LASTEXITCODE) { throw 'Ubuntu WSL requires python3, libtesseract and liblept' }
