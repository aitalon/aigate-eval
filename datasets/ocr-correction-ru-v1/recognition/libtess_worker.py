"""Persistent Linux worker. stdin and stdout carry a single JSON record per page."""

import ctypes as c
import ctypes.util
import json
import os
import sys

os.environ["OMP_THREAD_LIMIT"] = os.environ["OMP_NUM_THREADS"] = "1"


def bind(lib, name, restype, *args):
    func = getattr(lib, name)
    func.argtypes = args
    func.restype = restype
    return func


def serve(data_path):
    # Some native segmentation diagnostics write directly to fd 1. Keep the
    # reply pipe separate so even verbose pages still return exactly one JSON.
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    tess = c.CDLL(ctypes.util.find_library("tesseract"))
    lept = c.CDLL(ctypes.util.find_library("lept"))
    ptr, string, integer = c.c_void_p, c.c_char_p, c.c_int
    create = bind(tess, "TessBaseAPICreate", ptr)
    init = bind(tess, "TessBaseAPIInit3", integer, ptr, string, string)
    set_mode = bind(tess, "TessBaseAPISetPageSegMode", None, ptr, integer)
    set_image = bind(tess, "TessBaseAPISetImage2", None, ptr, ptr)
    get_tsv = bind(tess, "TessBaseAPIGetTsvText", ptr, ptr, integer)
    release = bind(tess, "TessDeleteText", None, ptr)
    clear = bind(tess, "TessBaseAPIClear", None, ptr)
    reset = bind(tess, "TessBaseAPIClearAdaptiveClassifier", None, ptr)
    delete = bind(tess, "TessBaseAPIDelete", None, ptr)
    version = bind(tess, "TessVersion", string)().decode()
    load = bind(lept, "pixRead", ptr, string)
    gray = bind(lept, "pixConvertTo8", ptr, ptr, integer)
    free = bind(lept, "pixDestroy", None, c.POINTER(ptr))
    api = create()
    try:
        if init(api, os.fsencode(data_path), b"rus+eng"):
            raise RuntimeError("Tesseract model load failed")
        set_mode(api, 3)
        for req in sys.stdin:
            src, image, result = ptr(), ptr(), None
            try:
                src = ptr(load(os.fsencode(json.loads(req))))
                if not src:
                    raise RuntimeError("Failed reading page")
                image = ptr(gray(src, 0))
                if not image:
                    raise RuntimeError("Grayscale conversion failed")
                reset(api)
                set_image(api, image)
                result = get_tsv(api, 0)
                if not result:
                    raise RuntimeError("Tesseract TSV read failed")
                reply = dict(version=version, tsv=c.string_at(result).decode("utf-8"))
            except Exception as exc:
                reply = {"error": str(exc)}
            finally:
                if result:
                    release(result)
                clear(api)
                free(c.byref(image))
                free(c.byref(src))
            print(json.dumps(reply), file=protocol_out, flush=True)
    finally:
        delete(api)
        protocol_out.close()


if __name__ == "__main__":
    serve(sys.argv[1])
