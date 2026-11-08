"""Offline cross-source split/provenance checks for Stage1 token datasets.

This ledger does not generate answers or run production actors/tools. Callers
supply independently verified semantic annotations before writing token files.
DAG-family holdouts and dictionary entity/alias holdouts are distinct axes.
"""
from .skill_manifest import _hash
import hashlib
import json
from pathlib import Path

import numpy as np


def document_sha256(ids,framing='uint32-le-eot0-v1'):
    """Canonical whole-document identity across the shared BOS/EOT chat frames.

    Generated build_prompt documents begin with their separator BOS0; original
    corpus documents end with EOT0. Rotate that one separator before hashing so
    an exclusion cannot be bypassed by changing only which document owns it.
    """
    values=np.asarray(ids)
    if values.ndim!=1 or not len(values) or not np.issubdtype(values.dtype,np.integer):
        raise ValueError('document IDs must be a nonempty integer vector')
    if values.min()<0 or values.max()>0xffffffff or np.count_nonzero(values==0)!=1:
        raise ValueError('whole document needs one unambiguous separator0')
    if framing=='chat-v1-bos':
        if values[0]!=0:raise ValueError('BOS-framed document must begin with0')
        values=np.r_[values[1:],0]
    elif framing!='uint32-le-eot0-v1' or values[-1]!=0:
        raise ValueError('unknown document framing or missing terminal EOT0')
    return hashlib.sha256(values.astype('<u4').tobytes()).hexdigest()


def evaluation_exclusions(manifests):
    """Verify external suite pins and return their union of whole-document IDs."""
    pins,documents={},set()
    for name,(path,expected) in manifests.items():
        path=Path(path);_hash(expected,'evaluation manifest')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('sealed evaluation manifest differs: '+name)
        content=json.loads(path.read_text())
        rows=content.get('retention_document_hashes',content.get('evaluation_document_hashes'))
        if rows is None:raise ValueError('evaluation manifest lacks whole-document exclusions: '+name)
        for digest in rows:_hash(digest,'evaluation document')
        pins[name]=expected;documents.update(rows)
    return pins,frozenset(documents)


class Ledger:
    def __init__(self, profile_sha256, tokenizer_sha256, *, heldout_families=None,
                 entity_splits=None, max_documents=100000, retention_manifest_sha256=None,
                 retention_document_hashes=(),evaluation_manifests=None,evaluation_document_hashes=()):
        _hash(profile_sha256, "profile")
        _hash(tokenizer_sha256, "tokenizer")
        self.profile, self.tokenizer = profile_sha256, tokenizer_sha256
        self.heldout = dict(heldout_families or {})
        self.entities = dict(entity_splits or {})
        self.retention = frozenset(retention_document_hashes)
        self.retention_manifest = retention_manifest_sha256
        self.evaluation_manifests=dict(evaluation_manifests or {})
        self.evaluations=frozenset(evaluation_document_hashes)
        if self.evaluations and not self.evaluation_manifests:
            raise ValueError('evaluation exclusions need their sealed manifest pins')
        for name,digest in self.evaluation_manifests.items():_hash(digest,'evaluation manifest '+name)
        for digest in self.evaluations:_hash(digest,'evaluation document')
        if self.retention or retention_manifest_sha256 is not None:
            _hash(retention_manifest_sha256, "retention manifest")
        if len(self.retention|self.evaluations) > max_documents:
            raise ValueError("bounded retention exclusion ledger limit reached")
        for digest in self.retention:
            _hash(digest, "retention document")
        self.limit = max_documents
        self.documents, self.families, self.arguments, self.leaf_arguments = {}, {}, {}, {}
        self.counts = {split: 0 for split in ("train", "valid", "test")}

    def add(self, document_sha256, split, provenance):
        _hash(document_sha256, "document")
        if document_sha256 in self.retention:
            raise ValueError("sealed retention document is excluded from unified SFT mixtures")
        if document_sha256 in self.evaluations:
            raise ValueError('sealed evaluation document is excluded from unified SFT mixtures')
        source_document=provenance.get('source_document_sha256')
        if source_document is not None:
            _hash(source_document,'original source document')
            if source_document in self.retention|self.evaluations:
                raise ValueError('sealed evaluation source document cannot be reframed into training')
        if split not in self.counts:
            raise ValueError("unknown semantic split")
        if len(self.documents) >= self.limit:
            raise ValueError("bounded ledger document limit reached")
        if document_sha256 in self.documents:
            raise ValueError("duplicate document across unified sources")
        if provenance.get("profile_sha256") != self.profile or provenance.get("tokenizer_sha256") != self.tokenizer:
            raise ValueError("dataset profile/tokenizer differs from sealed bundle")
        _hash(provenance["source_manifest_sha256"], "source manifest")
        kind = provenance.get("kind")
        if kind not in ("language", "skill", "actor"):
            raise ValueError("unclassified auxiliary source")
        if provenance.get("structured_event_witness"):
            raise ValueError("structured event witnesses are not native token SFT")
        if kind == "actor" and provenance.get("native_token_replay") is not True:
            raise ValueError("actor SFT lacks native token replay")
        if kind == "language":
            if provenance.get("origin") != "pinned-natural-language-replay":
                raise ValueError("synthetic auxiliary tasks cannot be labeled language replay")
        else:
            leaves=provenance.get('leaf_argument_sha256s',[])
            for leaf in leaves:
                _hash(leaf,'composed leaf arguments')
                if leaf in self.leaf_arguments and self.leaf_arguments[leaf]!=split:
                    raise ValueError('composed leaf arguments cross unified sources/splits')
            family = provenance.get("family_sha256")
            _hash(family, "semantic family")
            if family in self.heldout and self.heldout[family] != split:
                raise ValueError("auxiliary source reintroduces a held-out graph family")
            axis = provenance.get("split_axis")
            if axis == "dag":
                if family in self.families and self.families[family] != split:
                    raise ValueError("graph family crosses unified sources/splits")
            elif axis=='argument':
                argument=provenance.get('argument_sha256')
                _hash(argument,'semantic arguments')
                if argument in self.arguments and self.arguments[argument]!=split:
                    raise ValueError('primitive arguments cross unified sources/splits')
            elif axis != "entity":
                raise ValueError("skill source lacks a declared DAG/entity holdout axis")
            used_entities = provenance.get("entity_ids", [])
            if axis == "entity" and not used_entities:
                raise ValueError("entity holdout lacks canonical body IDs")
            for entity in used_entities:
                if entity not in self.entities:
                    raise ValueError("unassigned canonical entity/body")
                if self.entities[entity] != split:
                    raise ValueError("held-out body/alias leaked through an auxiliary source")
            if axis == "dag":
                self.families[family] = split
            if axis == 'argument':self.arguments[argument]=split
            for leaf in leaves:self.leaf_arguments[leaf]=split
        self.documents[document_sha256] = split
        self.counts[split] += 1

    def summary(self):
        return dict(documents=len(self.documents), counts=dict(self.counts),
                    dag_families=len(self.families), entity_groups=len(self.entities),
                    duplicate_documents=0, cross_split_leakage=0,
                    retention_excluded_documents=len(self.retention), retention_manifest_sha256=self.retention_manifest,
                    evaluation_manifests=dict(self.evaluation_manifests),evaluation_excluded_documents=len(self.evaluations),
                    total_excluded_documents=len(self.retention|self.evaluations),argument_groups=len(self.arguments),
                    leaf_argument_groups=len(self.leaf_arguments),
                    scope="checks supplied annotations; requires independent trace verification upstream")
