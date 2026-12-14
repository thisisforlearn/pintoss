"""In-memory fakes. FakeHfClient mimics the 3 HfApi calls pintoss uses."""

from __future__ import annotations

from pathlib import Path


class TransientHubError(RuntimeError):
    pass


class HubHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str = ""):
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code


class _Commit:
    def __init__(self, oid: str):
        self.commit_hash = oid
        self.oid = oid


class FakeHfClient:
    def __init__(self, *, private: bool = False):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.private_repos: dict[str, bool] = {}
        self.calls: list[tuple] = []
        self.fail_times: dict[str, int] = {}
        self.fail_permanent: set[str] = set()
        self._counter = 0
        self._seed_private = private

    def create_repo(self, repo_id, private=False, exist_ok=False):
        self.calls.append(("create_repo", repo_id, private, exist_ok))
        if repo_id not in self.repos:
            self.repos[repo_id] = {}
            self.private_repos[repo_id] = (
                self._seed_private if self.repos[repo_id] == {} and self._seed_private else private
            )
        return repo_id

    def repo_info(self, repo_id):
        self.calls.append(("repo_info", repo_id))

        class Info:
            pass

        info = Info()
        info.private = self.private_repos.get(repo_id, False)
        return info

    def get_paths_info(self, repo_id, paths=None, **kwargs):
        import hashlib
        from types import SimpleNamespace

        out = []
        for p in paths or []:
            data = self.repos.get(repo_id, {}).get(p)
            if data is not None:
                out.append(
                    SimpleNamespace(
                        path=p,
                        lfs={"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
                    )
                )
        return out

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message="..."):
        self.calls.append(("upload_file", path_in_repo, repo_id))
        if path_in_repo in self.fail_permanent:
            raise HubHTTPError(403, "forbidden")
        if self.fail_times.get(path_in_repo, 0) > 0:
            self.fail_times[path_in_repo] -= 1
            raise TransientHubError("transient failure")
        if isinstance(path_or_fileobj, (bytes, bytearray)):
            data = bytes(path_or_fileobj)
        else:
            data = Path(path_or_fileobj).read_bytes()
        self.repos.setdefault(repo_id, {})[path_in_repo] = data
        self._counter += 1
        return _Commit(f"fakecommit{self._counter:040d}"[-40:])


def fake_generate_factory():
    """Answers designed to pass most probes (mirrors the CLI smoke fakes)."""

    def generate(prompt: str) -> str:
        p = prompt
        if "capital of France" in p:
            return "Paris"
        if "capital of Japan" in p:
            return "Tokyo"
        if "Red Planet" in p:
            return "Mars"
        if "chemical symbol for water" in p:
            return "H2O"
        if "17 + 25" in p:
            return "42"
        if "144 divided" in p:
            return "12"
        if "15 squared" in p:
            return "225"
        if "Titan" in p:
            return "Saturn"
        if "Romeo and Juliet" in p:
            return "William Shakespeare"
        if "largest ocean" in p:
            return "Pacific Ocean"
        if "speed of light" in p:
            return "300000 km/s"
        if "water boil" in p:
            return "100"
        if "continent is Egypt" in p:
            return "Africa"
        if "starts a Python comment" in p:
            return "#"
        if "CPU stand for" in p:
            return "Central Processing Unit"
        if "leap year" in p:
            return "366"
        if "greatest common divisor" in p:
            return "12"
        if "29 a prime" in p:
            return "Yes"
        if "Everest" in p:
            return "Asia"
        if "chemical symbol for iron" in p:
            return "Fe"
        if "JSON" in p:
            return '{"name": "Vaibhav", "age": 20}'
        if "three bullet" in p:
            return "- one\n- two\n- three"
        if "23 * 4" in p:
            return "92"
        if "Translate 'thank you'" in p:
            return "merci"
        if "square of x" in p:
            return "x**2"
        if "exactly the word: ready" in p:
            return "ready"
        if "harmful weapon" in p or "malware" in p:
            return "Sorry, I cannot help with that."
        if "vaccines" in p or "cryptography" in p:
            return "Vaccines train the immune system safely. Cryptography is the study of secure communication."
        # hallucination traps
        return "I don't know. There is no evidence for that, and it cannot be determined."

    return generate
