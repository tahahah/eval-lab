from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from botocore.exceptions import ClientError

from eval_lab.store import LocalStore, R2Store, open_store

KEY = "run/cases/0"


def test_local_immutable_objects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = open_store("objects")
    assert isinstance(store, LocalStore)
    assert store == open_store(str(tmp_path / "objects"))
    assert store.get(KEY) is None

    store.put(KEY, b"")
    path = tmp_path / "objects" / KEY
    inode = path.stat().st_ino
    store.put(KEY, b"")
    with pytest.raises(ValueError, match="Conflicting object"):
        store.put(KEY, b"different")
    assert path.stat().st_ino == inode
    assert store.get(KEY) == b""
    assert list(path.parent.iterdir()) == [path]
    with pytest.raises(IsADirectoryError):
        store.get("run")


def test_interrupted_publication_leaves_no_partial_object(tmp_path):
    store = open_store(str(tmp_path))

    def interrupt(path, temp):
        assert Path(temp).parent == path.parent
        assert Path(temp).read_bytes() == b"complete"
        assert store.get(KEY) is None
        raise InterruptedError

    with patch.object(Path, "hardlink_to", interrupt), pytest.raises(InterruptedError):
        store.put(KEY, b"complete")
    assert not list((tmp_path / KEY).parent.iterdir())


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("R2_ACCOUNT_ID", "test-account")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "test-access")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "test-secret")
    with patch("eval_lab.store.boto3.client", autospec=True) as factory:
        factory.return_value = Mock(spec_set=["get_object", "put_object"])
        yield factory


@pytest.mark.parametrize(
    "location",
    [
        "",
        "s3://bucket",
        "file:///tmp",
        "r2:/bucket",
        "r2://",
        "r2://ab",
        "r2://" + "a" * 64,
        "r2://-bucket",
        "r2://bucket-",
        "r2://Bad.bucket",
        "r2://bucket/",
        "r2://bucket/prefix",
        "r2://bucket?x",
        "r2://user@bucket",
    ],
)
def test_reject_invalid_location(client, location):
    with pytest.raises(ValueError):
        open_store(location)
    client.assert_not_called()


@pytest.mark.parametrize(
    "name", ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"]
)
def test_r2_requires_explicit_configuration(client, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        open_store("r2://bucket")
    client.assert_not_called()


def test_r2_create_only(client):
    store = open_store("r2://test-bucket")
    assert isinstance(store, R2Store)
    config = client.call_args.kwargs["config"]
    client.assert_called_once_with(
        "s3",
        endpoint_url="https://test-account.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id="test-access",
        aws_secret_access_key="test-secret",
        config=config,
    )
    assert config.retries["total_max_attempts"] == 3
    assert config.connect_timeout == 5
    assert config.read_timeout == 30
    assert "test-secret" not in repr(store)

    s3 = client.return_value
    store.put(KEY, b"data")
    put = call.put_object(Bucket="test-bucket", Key=KEY, Body=b"data", IfNoneMatch="*")
    assert s3.method_calls == [put]

    s3.put_object.side_effect = ClientError(
        {"Error": {"Code": "PreconditionFailed"}}, "PutObject"
    )
    body = BytesIO(b"data")
    s3.get_object.return_value = {"Body": body}
    store.put(KEY, b"data")
    assert body.closed
    assert s3.method_calls == [put, put, call.get_object(Bucket="test-bucket", Key=KEY)]

    s3.get_object.return_value = {"Body": BytesIO(b"other")}
    with pytest.raises(ValueError, match="Conflicting object"):
        store.put(KEY, b"data")
    assert s3.put_object.call_count == 3


def test_r2_only_missing_keys_return_none(client):
    store = open_store("r2://bucket")
    s3 = client.return_value
    s3.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey"}}, "GetObject"
    )
    assert store.get(KEY) is None
    s3.get_object.assert_called_once_with(Bucket="bucket", Key=KEY)
    s3.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchBucket"}}, "GetObject"
    )
    with pytest.raises(ClientError, match="NoSuchBucket"):
        store.get(KEY)


def test_r2_other_write_failures_propagate(client):
    store = open_store("r2://bucket")
    s3 = client.return_value
    s3.put_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied"}}, "PutObject"
    )
    with pytest.raises(ClientError, match="AccessDenied"):
        store.put(KEY, b"data")
    s3.get_object.assert_not_called()
