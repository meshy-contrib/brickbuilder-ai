import asyncio
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi import HTTPException

from src.utils import fal_provider_client, generate_3d_model_from_image as mesh_module
from src.utils.falApiClient import FalApiClient


IMAGE_URL = "https://example.com/image.png"
GLB_URL = "https://example.com/model.glb"
MESHY_ENDPOINT = "fal-ai/meshy/v7.1/image-to-3d"


@pytest.fixture
def fal_sdk(monkeypatch):
    client = Mock()
    monkeypatch.setenv("FAL_KEY", "test-id:test-secret")
    monkeypatch.setattr(fal_provider_client.fal_client, "SyncClient", lambda key: client)
    return client


def test_meshy_downloads_glb_for_brick_conversion(monkeypatch, tmp_path, fal_sdk):
    fal_sdk.subscribe.return_value = {"model_glb": {"url": GLB_URL}}

    def download(request):
        assert request.method == "GET"
        assert str(request.url) == GLB_URL
        return httpx.Response(200, content=b"glTF mock")

    client = httpx.AsyncClient(transport=httpx.MockTransport(download))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(mesh_module.tempfile, "mkdtemp", lambda: str(tmp_path))
    artifacts = {"ldr_file": "output.ldr", "vox_file": "output.vox", "xyzrgb_file": "output.xyzrgb"}

    def convert(mesh_path, **kwargs):
        assert Path(mesh_path).read_bytes() == b"glTF mock"
        return artifacts

    monkeypatch.setattr(mesh_module, "glb2brick", convert)

    result = asyncio.run(mesh_module.generate_3d_model_from_image(IMAGE_URL, model="meshy"))

    assert result[:5] == (str(tmp_path / "model.glb"), *artifacts.values(), GLB_URL)
    assert fal_sdk.subscribe.call_args.args == (MESHY_ENDPOINT,)
    assert fal_sdk.subscribe.call_args.kwargs["arguments"] == {"image_url": IMAGE_URL}
    fal_sdk.upload.assert_not_called()


def test_meshy_uses_uploaded_url_for_base64_images(fal_sdk):
    fal_sdk.upload.return_value = IMAGE_URL
    fal_sdk.subscribe.return_value = {"model_glb": {"url": GLB_URL}}

    assert FalApiClient().generate_3d_model("aW1hZ2U=", "meshy", is_base64=True) == GLB_URL
    fal_sdk.upload.assert_called_once_with(b"image", "image/jpeg")
    assert fal_sdk.subscribe.call_args.args == (MESHY_ENDPOINT,)
    assert fal_sdk.subscribe.call_args.kwargs["arguments"] == {"image_url": IMAGE_URL}


@pytest.mark.parametrize("provider_error", [None, RuntimeError("fal failed")])
def test_meshy_failure_does_not_fall_back_to_another_model(fal_sdk, provider_error):
    fal_sdk.subscribe.return_value = {}
    fal_sdk.subscribe.side_effect = provider_error

    with pytest.raises(HTTPException) as exc:
        FalApiClient().generate_3d_model(IMAGE_URL, "meshy")

    assert exc.value.status_code == 500
    assert exc.value.detail == "Processing failed - unable to complete conversion"
    assert fal_sdk.subscribe.call_count == 1
    assert fal_sdk.subscribe.call_args.args == (MESHY_ENDPOINT,)
