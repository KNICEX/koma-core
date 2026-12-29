"""Build and exercise exactly the files extracted by koodo-koma."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

MODELS = ("models/segment/layout-unet.onnx", "models/segment/PP-OCRv5_server_det.onnx")
RESOURCES = json.loads(Path(__file__).with_name("worker-resources.json").read_text())


def check_models(root):
    for name in MODELS:
        pointer = subprocess.check_output(["git", "show", "HEAD:" + name], text=True)
        fields = dict(line.split(" ", 1) for line in pointer.splitlines())
        path = root / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (fields["version"] != "https://git-lfs.github.com/spec/v1"
                or fields["oid"] != "sha256:" + digest
                or int(fields["size"]) != path.stat().st_size):
            raise ValueError(f"Missing or corrupt LFS model: {path}")


def verify_predictions(body, replay):
    if not isinstance(body["panels"], list) or replay["panels"] != body["panels"]:
        raise RuntimeError("Invalid CPU prediction or different replay result")
    expected = list(range(len(body["panels"])))
    for direction in ("rtl", "ltr"):
        for result in (body, replay):
            order = result["reading_order"][direction]
            if (not isinstance(order, list) or any(type(i) is not int for i in order)
                    or sorted(order) != expected):
                raise RuntimeError(f"Invalid {direction} reading order")
        if body["reading_order"][direction] != replay["reading_order"][direction]:
            raise RuntimeError(f"Different {direction} replay order")


def smoke(root):
    windows = os.name == "nt"
    worker = root / ("koma-layout-worker.exe" if windows else "koma-layout-worker")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root.parent)}
    if windows:
        env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP")}
        env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    else:
        worker.chmod(0o755)

    def request(args, **payload):
        result = subprocess.run(
            [worker, *args], env=env, cwd=root.parent, timeout=180, check=True,
            input=json.dumps(dict(protocol_version=1, id=17, **payload)) + "\n",
            text=True, stdout=subprocess.PIPE,
        )
        reply = json.loads(result.stdout)
        if reply.get("ok") is not True or reply["id"] != 17 or reply["protocol_version"] != 1:
            raise RuntimeError(reply)
        return reply["body"]

    # Uncompressed 24-bit BMP, with a black frame on a white page.
    pixels = bytearray(b"\xff" * (256 * 256 * 3))
    for y in range(16, 240):
        for x in range(16, 240):
            if x in (16, 239) or y in (16, 239):
                offset = 3 * (256 * y + x)
                pixels[offset:offset + 3] = bytes(3)
    image = root.parent / "page.bmp"
    image.write_bytes(struct.pack("<2sI4xIIiiHH24x", b"BM", 54 + len(pixels),
                                  54, 40, 256, 256, 1, 24) + pixels)
    args = [root / model for model in MODELS]
    body = request([*args, "--device", "cpu", "--freeze", root.parent], image=str(image))
    replay = request(["--replay"], image=str(image) + ".bin")
    verify_predictions(body, replay)
    print("Replay and CPU inference passed")


def package(target, version):
    files = RESOURCES[target]
    archive = Path(f"artifacts/koma-core-{target}-{version}.zip")
    if target == "windows-x86_64":
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as out:
            for name in files:
                source = Path(name) if name in MODELS else Path("artifacts/bin") / name
                out.write(source, "koma-core/" + name)
    else:
        shutil.copyfile("artifacts/koma-core-macos-arm64-local.zip", archive)

    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(archive) as data:
        names = data.namelist()
        if len(set(names)) != len(names) or any(
            not name.startswith("koma-core/") or ".." in name.split("/") or "\\" in name
            for name in names
        ):
            raise ValueError("Invalid ZIP layout")
        for name in files:
            member = data.getinfo("koma-core/" + name)
            if not member.file_size:
                raise ValueError(f"Empty resource: {name}")
            data.extract(member, directory)
        root = Path(directory) / "koma-core"
        check_models(root)
        smoke(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["check-models"]:
        check_models(Path("."))
    elif sys.argv[1:] == ["package"]:
        package(os.environ["TARGET"], os.environ["VERSION"])
    else:
        sys.exit("Expected check-models or package")
