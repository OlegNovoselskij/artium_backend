import pytest
from botocore.stub import Stubber

from app.exceptions import ObjectNotFound, StorageUnavailable
from app.storage import S3Storage


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [
        ("NoSuchKey", 404, ObjectNotFound),
        # without the right to list the bucket S3 hides a missing object behind AccessDenied: worth a retry
        ("AccessDenied", 403, StorageUnavailable),
    ],
)
def test_a_missing_object_differs_from_a_failing_storage(code, status, expected):
    storage = S3Storage(
        endpoint_url="http://s3.test",
        public_endpoint_url="http://s3.test",
        access_key="k",
        secret_key="s",
        bucket="b",
        region="eu-north-1",
    )
    with Stubber(storage._client) as s3:
        s3.add_client_error("get_object", service_error_code=code, http_status_code=status)
        with pytest.raises(StorageUnavailable) as caught:
            storage.read_object("ocr-results/a.extracted.json", 100)
    assert type(caught.value) is expected
