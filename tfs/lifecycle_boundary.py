"""Passive actor/transport seam and independent package/result receipt checks.

No concrete actor tensor layout is guessed here. The model owner supplies the
codec for its pinned ABI, including compiled wait/wake and result insertion.
The transport receives the complete actor-selected request unchanged.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Protocol

from . import lifecycle_network as L
from . import msg as M
from . import msg_rt as MR
from . import native_capability as NC
from . import native_ttl as NT


def load_actor_abi(path, *, expected_sha256, expected_file_sha256=None):
    """Pin main's authoritative schema; never validate/narrow raw tensor cells here."""
    raw = Path(path).read_bytes()
    if expected_file_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_file_sha256:
        raise ValueError("external actor ABI file-byte hash differs")
    manifest = json.loads(raw)
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    actual = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if actual != expected_sha256 or manifest.get("sha256") != expected_sha256:
        raise ValueError("external actor ABI hash differs")
    if manifest.get("version") != 1:
        raise ValueError("unsupported external actor ABI")
    for name, size in (("intent", 32), ("result", 24)):
        fields = manifest[name]
        if (len(fields) != size or set(fields.values()) != set(range(size)) or
                fields.get("reserved") != size - 1):
            raise ValueError("external actor tensor field map differs")
    return manifest


class ActorCodec(Protocol):
    abi_sha256: str

    def pending(self):
        """Return the next compiled actor emission, or None. Never host-route."""

    def insert_external_result(self, emission, completion):
        """Copy signed_payload_bytes into the opaque arena; compiled projectors/wake own consumption.

        The quoted token witness is verifier metadata, never a host-formatted
        replacement for the actor Result tensor or compiled result projection.
        """


@dataclass(frozen=True)
class VerifiedCompletion:
    request_sha256: str
    signed_reply_sha256: str
    raw_result_sha256: str
    signed_payload_bytes: bytes
    consumed_result_sha256: str
    source_package_id: str
    target_package_id: str
    source_descriptor_id: str
    target_descriptor_id: str
    projection_sha256: str | None
    projection_verification_sha256: str | None
    projection_kind: str
    quoted_tokens_witness: tuple[int, ...]


class ExternalCallSeam:
    """Opaque scheduling mechanics; all action selection and actor state stay upstream.

    This is an adapter interface, not the pending concrete binary/tensor ABI.
    Origin authentication and completion verification are trusted external code,
    never booleans copied from an emission. No default stub grants either gate.
    """

    def __init__(self, codec: ActorCodec, *, expected_abi_sha256, authenticate_origin, transport,
                 verify_completion):
        if not expected_abi_sha256 or codec.abi_sha256 != expected_abi_sha256:
            raise ValueError("actor codec ABI is absent or differs")
        if not callable(authenticate_origin) or not callable(verify_completion):
            raise ValueError("independent origin and result verifiers required")
        self.codec, self.origin, self.transport = codec, authenticate_origin, transport
        self.verify = verify_completion

    def step(self):
        emission = self.codec.pending()
        if emission is None:
            return False
        if self.origin(emission) is not True:
            raise ValueError("actor emission lacks authenticated model origin")
        # The codec's object includes target/service/request/actor/payload/source/
        # wait/deadline/budgets. This seam neither chooses nor rewrites those fields.
        transaction = self.transport.submit(emission)
        completion = self.verify(emission, transaction)
        if not isinstance(completion, VerifiedCompletion):
            raise ValueError("verified package/result completion required")
        if (completion.projection_kind != "protected-safe-base-result-v1" or
                completion.projection_verification_sha256 is None):
            raise ValueError("compiled actor consumption requires a protected safe-result projection")
        self.codec.insert_external_result(emission, completion)
        return True


def verify_result_binding(request, reply, source_card, target_card, *, pinned_card_hashes,
                          source_package_id, target_package_id, lay, require_projection=True,
                          projection_verifier=None, projection_verifier_sha256=None):
    if any(not isinstance(p, str) or len(p) != 64 for p in (source_package_id, target_package_id)):
        raise ValueError("externally pinned complete package IDs required")
    cards = [source_card] if source_card == target_card else [source_card, target_card]
    L.verify_trace(cards, [(request, reply)], [c["agent_id"] for c in cards],
                   pinned_card_hashes={c["agent_id"]: pinned_card_hashes[c["agent_id"]] for c in cards})
    src, dst = (NC.verify_descriptor(c["ext"][NC.EXT]) for c in (source_card, target_card))
    if NC.package_of(source_card, src) != source_package_id or NC.package_of(target_card, dst) != target_package_id:
        raise ValueError("signed peer package binding differs")
    call, result = request["ext"][NC.EXT], reply.get("ext", {}).get(NC.EXT, {})
    if (call.get("source_package_id") != source_package_id or call.get("target_package_id") != target_package_id or
            call.get("capability_id") != dst["descriptor_id"] or reply["status"] != "ok" or
            result.get("package_id") != target_package_id or result.get("capability_id") != dst["descriptor_id"] or
            result.get("request_sha256") != MR.env_hash(request) or result.get("skill") != call.get("skill")):
        raise ValueError("request/result/package/descriptor binding differs")
    projection = dst["abi"].get("result_projections", {}).get(call["skill"])
    raw = result.get("tokens")
    if (not isinstance(raw, list) or type(call.get("max_output")) is not int or
            len(raw) > call["max_output"] or any(type(t) is not int or not 0 <= t < dst["abi"]["vocabulary"] for t in raw)):
        raise ValueError("signed raw result lies outside bounded capability ABI")
    if projection is None:
        if require_projection or "data_tokens" in result:
            raise ValueError("protected safe-result projection absent")
        kind, projection_sha, projection_proof = "lossy-quoted-fixture", None, None
    else:
        data_abi = {"format": projection["format"], "projection_sha256": projection["sha256"],
                    "width": projection["width"], "specials": projection["specials"],
                    "base_vocabulary": dst["abi"]["base_vocabulary"]}
        if call.get("data_abi") != data_abi:
            raise ValueError("signed projection ABI differs")
        data = result.get("data_tokens")
        if (not isinstance(data, list) or len(data) > call["max_output"] * projection["width"] or
                any(type(t) is not int or not 0 <= t < min(lay.v0, data_abi["base_vocabulary"]) or
                    t in set(projection["specials"]) | set(lay.specials) for t in data)):
            raise ValueError("projected result contains unsafe tokens")
        if not callable(projection_verifier) or not projection_verifier_sha256:
            raise ValueError("independent pinned projection verifier required")
        expected_proof = {"request_sha256": MR.env_hash(request), "reply_sha256": MR.env_hash(reply),
                          "raw_sha256": L.digest(result["tokens"]), "data_sha256": L.digest(data),
                          "projection_sha256": projection["sha256"],
                          "verifier_sha256": projection_verifier_sha256}
        if projection_verifier(request, reply, dst) != expected_proof:
            raise ValueError("projection replay/authentication binding differs")
        projection_proof = L.digest(expected_proof)
        kind, projection_sha = "protected-safe-base-result-v1", projection["sha256"]
    page = NT.quoted_page(reply, lay)
    if any(t == lay.EOT or t in lay.markers for t in page):
        raise ValueError("control token escaped result quotation")
    return VerifiedCompletion(MR.env_hash(request), MR.env_hash(reply), L.digest(result["tokens"]), MR.canon(reply),
        L.digest(page), source_package_id, target_package_id, src["descriptor_id"], dst["descriptor_id"],
        projection_sha, projection_proof, kind, tuple(page))


def verify_package_fixture(receipt, package_dir, *, expected_package_id, trusted_cards):
    from crowd import agent_package as A
    package = A.check_package(package_dir, expected_package_id)
    hashes = {c["agent_id"]: L.digest(c) for c in trusted_cards}
    verified = L.verify_fixture_receipt(receipt, hashes, pinned_card_hashes=hashes,
                                         expected_package_id=expected_package_id)
    descriptors = {str(j): c["ext"][NC.EXT]["descriptor_id"] for j, c in enumerate(receipt["cards"])}
    if package["capabilities"].get("fixture_peer_descriptors") != descriptors:
        raise ValueError("package does not pin these exact development peer descriptors")
    cards = {c["agent_id"]: c for c in receipt["cards"]}
    lay = M.Layout(70, P=2, D=1)
    results = [verify_result_binding(req, rep, cards[req["from"]], cards[req["to"]],
        pinned_card_hashes=hashes, source_package_id=expected_package_id, target_package_id=expected_package_id,
        lay=lay, require_projection=False) for req, rep in receipt["pairs"]]
    # Opaque raw bytes go only to the main-owned codec. JSON receipts bind their
    # hash rather than treating a host-generated token page as a runtime result.
    records = [{k: v for k, v in vars(r).items() if k != "signed_payload_bytes"} for r in results]
    return {"package_id": expected_package_id, "trace_id": verified["trace_id"],
            "descriptor_ids": descriptors, "results": records,
            "scope": "signed raw-result and safe quotation bindings; lossy fixtures are not actor-consumable projections"}
