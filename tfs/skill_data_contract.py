"""Offline cross-source split/provenance checks for Stage1 token datasets.

This ledger does not generate answers or run production actors/tools. Callers
supply independently verified semantic annotations before writing token files.
DAG-family holdouts and dictionary entity/alias holdouts are distinct axes.
"""
from .skill_manifest import _hash


class Ledger:
    def __init__(self, profile_sha256, tokenizer_sha256, *, heldout_families=None,
                 entity_splits=None, max_documents=100000, retention_manifest_sha256=None,
                 retention_document_hashes=()):
        _hash(profile_sha256, "profile")
        _hash(tokenizer_sha256, "tokenizer")
        self.profile, self.tokenizer = profile_sha256, tokenizer_sha256
        self.heldout = dict(heldout_families or {})
        self.entities = dict(entity_splits or {})
        self.retention = frozenset(retention_document_hashes)
        self.retention_manifest = retention_manifest_sha256
        if self.retention or retention_manifest_sha256 is not None:
            _hash(retention_manifest_sha256, "retention manifest")
        if len(self.retention) > max_documents:
            raise ValueError("bounded retention exclusion ledger limit reached")
        for digest in self.retention:
            _hash(digest, "retention document")
        self.limit = max_documents
        self.documents, self.families = {}, {}
        self.counts = {split: 0 for split in ("train", "valid", "test")}

    def add(self, document_sha256, split, provenance):
        _hash(document_sha256, "document")
        if document_sha256 in self.retention:
            raise ValueError("sealed retention document is excluded from unified SFT mixtures")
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
            family = provenance.get("family_sha256")
            _hash(family, "semantic family")
            if family in self.heldout and self.heldout[family] != split:
                raise ValueError("auxiliary source reintroduces a held-out graph family")
            axis = provenance.get("split_axis")
            if axis == "dag":
                if family in self.families and self.families[family] != split:
                    raise ValueError("graph family crosses unified sources/splits")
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
        self.documents[document_sha256] = split
        self.counts[split] += 1

    def summary(self):
        return dict(documents=len(self.documents), counts=dict(self.counts),
                    dag_families=len(self.families), entity_groups=len(self.entities),
                    duplicate_documents=0, cross_split_leakage=0,
                    retention_excluded_documents=len(self.retention), retention_manifest_sha256=self.retention_manifest,
                    scope="checks supplied annotations; requires independent trace verification upstream")
