"""Architecture-independent public extraction runtime.

``ExtractorRuntimeMixin`` holds the public extraction API (``extract``,
``batch_extract``, ``extract_entities``, ``classify_text``, chunked long-text
helpers, and result formatting). Both the span and boundary public model
classes mix it in so they expose an identical interface.

The mixin intentionally defines no ``__init__`` so that
``PreTrainedModel.from_pretrained`` can instantiate the concrete model class
normally. Per-instance caches (e.g. the inference collator) are created lazily.

Architecture-specific behavior is confined to candidate production
(``_extract_from_batch``); output formatting is shared. The span model uses the
span-rep candidate path implemented here; the boundary model overrides
``_extract_from_batch`` with its sparse candidate decoder.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Union, Tuple, TYPE_CHECKING

import torch

logger = logging.getLogger(__name__)

from gliner2._native import FAST_CORE
from gliner2.inference.schema import (  # noqa: F401 - compatibility exports
    AttributeGroup,
    RegexValidator,
    StructureBuilder,
    Schema,
)
from gliner2.processor import PreprocessedBatch
from gliner2.inference.chunking import merge_chunk_results, split_text_into_chunks
from gliner2.processing.word_splitter import word_splitter_from
from gliner2.inference.overlap import normalize_overlap_policy
from gliner2.inference.candidate_decoder import finalize_spans

if TYPE_CHECKING:
    from gliner2.api_client import GLiNER2API


def _is_score(value: object) -> bool:
    """True for a confidence scalar, excluding bools."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_classification(value: object, include_confidence: bool) -> object:
    """Format a single- or multi-label classification, including JSON lists.

    Args:
        value: ``(label, score)``, JSON ``[label, score]``, or a list of pairs.
        include_confidence: When True, keep scores on the public payload.

    Returns:
        A label, a ``{label, confidence}`` dict, or a list of those.
    """
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, (list, tuple)):
            if include_confidence:
                return [{"label": item[0], "confidence": item[1]} for item in value]
            return [item[0] for item in value]
        # A pair is only a (label, score) if the score is numeric; a
        # two-label list stays a list.
        if len(value) == 2 and isinstance(first, str) and _is_score(value[1]):
            label, conf = value
            return {"label": label, "confidence": conf} if include_confidence else label
    return value


def format_results(
    results: Dict,
    include_confidence: bool = False,
    requested_relations: Optional[List[str]] = None,
    classification_tasks: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Format extraction results into the public AutoExtractor payload."""
    formatted = {}
    relations = {}
    requested_relations = requested_relations or []
    classification_tasks = classification_tasks or []

    for key, value in results.items():
        is_classification = key in classification_tasks
        is_relation = False

        if not is_classification:
            if key in requested_relations:
                is_relation = True
            elif isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], tuple) and len(value[0]) == 2:
                    is_relation = True
                elif isinstance(value[0], dict) and "head" in value[0] and "tail" in value[0]:
                    is_relation = True

        if is_classification:
            formatted[key] = _format_classification(value, include_confidence)
        elif is_relation:
            relations[key] = value if isinstance(value, list) else []
        elif isinstance(value, list):
            if len(value) == 0:
                formatted[key] = {} if key == "entities" else value
            elif isinstance(value[0], dict):
                if key == "entities":
                    formatted[key] = format_entity_dict(value[0], include_confidence)
                else:
                    formatted[key] = [format_struct(v, include_confidence) for v in value]
            elif isinstance(value[0], tuple):
                if include_confidence:
                    formatted[key] = [{"label": l, "confidence": c} for l, c in value]
                else:
                    formatted[key] = [l for l, _ in value]
            else:
                formatted[key] = value
        elif isinstance(value, tuple):
            label, conf = value
            formatted[key] = {"label": label, "confidence": conf} if include_confidence else label
        elif isinstance(value, dict):
            formatted[key] = format_struct(value, include_confidence)
        else:
            formatted[key] = value

    for rel in requested_relations:
        if rel not in relations:
            relations[rel] = []

    if relations:
        formatted["relation_extraction"] = relations

    return formatted


def format_entity_dict(entities: Dict, include_confidence: bool) -> Dict:
    """Deduplicate and optionally keep confidence on an entity-type map."""
    formatted = {}
    for name, spans in entities.items():
        if isinstance(spans, list):
            unique = []
            seen = set()
            for span in spans:
                if isinstance(span, tuple):
                    text, conf, start, end = span
                    if text and (text.lower(), start, end) not in seen:
                        seen.add((text.lower(), start, end))
                        unique.append(
                            {"text": text, "confidence": conf} if include_confidence else text
                        )
                elif isinstance(span, dict):
                    text = span.get("text", "")
                    if "start" in span and "end" in span:
                        key = (text.lower(), span["start"], span["end"])
                    else:
                        key = (text.lower(), None, None)
                    if text and key not in seen:
                        seen.add(key)
                        unique.append(span)
                else:
                    if span and span.lower() not in seen:
                        seen.add(span.lower())
                        unique.append(span)
            formatted[name] = unique
        elif isinstance(spans, tuple):
            text, conf, _, _ = spans
            formatted[name] = (
                {"text": text, "confidence": conf} if include_confidence and text else text
            )
        else:
            formatted[name] = spans or None
    return formatted


def format_struct(struct: Dict, include_confidence: bool) -> Dict:
    """Deduplicate and optionally keep confidence on a structure instance."""
    formatted = {}
    for field, value in struct.items():
        if isinstance(value, list):
            unique = []
            seen = set()
            for v in value:
                if isinstance(v, tuple):
                    text, conf, start, end = v
                    if text and (text.lower(), start, end) not in seen:
                        seen.add((text.lower(), start, end))
                        unique.append(
                            {"text": text, "confidence": conf} if include_confidence else text
                        )
                elif isinstance(v, dict):
                    text = v.get("text", "")
                    if "start" in v and "end" in v:
                        key = (text.lower(), v["start"], v["end"])
                    else:
                        key = (text.lower(), None, None)
                    if text and key not in seen:
                        seen.add(key)
                        unique.append(v)
                else:
                    if v and v.lower() not in seen:
                        seen.add(v.lower())
                        unique.append(v)
            formatted[field] = unique
        elif isinstance(value, tuple):
            text, conf, _, _ = value
            formatted[field] = (
                {"text": text, "confidence": conf} if include_confidence and text else text
            )
        elif value:
            formatted[field] = value
        else:
            formatted[field] = None
    return formatted


class ExtractorRuntimeMixin:
    """Shared public extraction API for span and boundary architectures."""

    _ENTITY_RESULT_KEYS = frozenset({"text", "confidence", "start", "end"})

    # When True (default), a per-sample extraction failure propagates instead of
    # being swallowed into an empty result. Batch jobs can set this to False to
    # opt into resilient extraction, where failures are logged and the offending
    # sample yields ``{}``.
    strict_extraction: bool = True

    # Use two grouped accelerator reads during span decoding.
    sync_collapsed_decode: bool = True

    @classmethod
    def from_api(
        cls,
        api_key: str = None,
        api_base_url: str = None,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> "GLiNER2API":
        """Load from API instead of local model."""
        from gliner2.api_client import GLiNER2API

        return GLiNER2API(
            api_key=api_key, api_base_url=api_base_url, timeout=timeout, max_retries=max_retries
        )

    def create_schema(self) -> Schema:
        """Create a new schema builder."""
        return Schema()

    # =========================================================================
    # Main Batch Extraction
    # =========================================================================

    @torch.inference_mode()
    def batch_extract(
        self,
        texts: List[str],
        schemas: Union[Schema, List[Schema], Dict, List[Dict]],
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
        hidden_states: Optional[List[torch.Tensor]] = None,
    ) -> List[Dict[str, Any]]:
        """Extract from multiple texts with parallel preprocessing.

        Args:
            texts: Input texts.
            schemas: One schema for every text, or one per text.
            batch_size: Texts per encoder pass; ignored with ``hidden_states``.
            threshold: Default span threshold.
            num_workers: DataLoader workers for collation.
            format_results: Return the public formatted payload.
            include_confidence: Keep confidence scores on the payload.
            include_spans: Keep character offsets on the payload.
            max_len: Optional word-token cap per text.
            overlap_policy: Optional span overlap policy override.
            hidden_states: Optional precomputed encoder output, one tensor per
                text; all texts then collate as one batch. See ``encode_tokens``.

        Returns:
            One result dict per text.

        Raises:
            ValueError: On a bad ``batch_size`` or a schema/state count mismatch.
        """
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        if hidden_states is not None and len(hidden_states) != len(texts):
            raise ValueError(
                f"hidden_states count ({len(hidden_states)}) != text count ({len(texts)})"
            )

        self.eval()
        self.processor.change_mode(is_training=False)

        if isinstance(schemas, list):
            if len(schemas) != len(texts):
                raise ValueError(f"Schema count ({len(schemas)}) != text count ({len(texts)})")
            schema_list = schemas
        else:
            schema_list = [schemas] * len(texts)

        schema_dicts, metadata_list = self._build_schema_dicts_and_metadata(schema_list)
        if overlap_policy is not None:
            overlap_policy = normalize_overlap_policy(overlap_policy)
            for metadata in metadata_list:
                metadata["_overlap_policy"] = overlap_policy

        dataset = list(zip(texts, schema_dicts))

        if hidden_states is not None:
            batches = [
                self.processor.collate_fn_inference(
                    dataset, max_len=max_len, architecture=self.architecture
                )
            ]
        elif num_workers == 0:
            if len(dataset) <= batch_size:
                batches = [
                    self.processor.collate_fn_inference(
                        dataset, max_len=max_len, architecture=self.architecture
                    )
                ]
            else:
                batches = (
                    self.processor.collate_fn_inference(
                        dataset[start : start + batch_size],
                        max_len=max_len,
                        architecture=self.architecture,
                    )
                    for start in range(0, len(dataset), batch_size)
                )
        else:
            from torch.utils.data import DataLoader

            # Lazy: trainer.py imports peft/torch.optim, which inference-only
            # workloads should not pay to import when num_workers == 0.
            from gliner2.training.trainer import ExtractorCollator

            if max_len is None:
                if getattr(self, "_inference_collator", None) is None:
                    self._inference_collator = ExtractorCollator(
                        self.processor, is_training=False, architecture=self.architecture
                    )
                collator = self._inference_collator
            else:
                collator = ExtractorCollator(
                    self.processor, is_training=False, max_len=max_len, architecture=self.architecture
                )
            batches = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collator,
                pin_memory=True if torch.cuda.is_available() else False,
            )

        all_results = []
        sample_idx = 0
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        for batch in batches:
            batch = batch.to(device, dtype if dtype != torch.float32 else None)
            batch_results = self._extract_from_batch(
                batch,
                threshold,
                metadata_list[sample_idx : sample_idx + len(batch)],
                include_confidence,
                include_spans,
                hidden_states=hidden_states,
            )

            if format_results:
                for i, result in enumerate(batch_results):
                    meta = metadata_list[sample_idx + i]
                    requested_relations = meta.get("relation_order", [])
                    classification_tasks = meta.get("classification_tasks", [])
                    batch_results[i] = self.format_results(
                        result, include_confidence, requested_relations, classification_tasks
                    )

            all_results.extend(batch_results)
            sample_idx += len(batch)

        return all_results

    def _build_schema_dicts_and_metadata(
        self, schema_list: List[Any]
    ) -> Tuple[List[Dict], List[Dict]]:
        """Normalize schemas into ``(schema_dicts, metadata_list)``."""
        schema_dicts: List[Dict] = []
        metadata_list: List[Dict] = []

        for schema in schema_list:
            if hasattr(schema, "build"):
                schema_dict = schema.build()
                classification_tasks = [c["task"] for c in schema_dict.get("classifications", [])]
                metadata = {
                    "field_metadata": schema._field_metadata,
                    "entity_metadata": schema._entity_metadata,
                    "relation_metadata": getattr(schema, "_relation_metadata", {}),
                    "relation_descriptions": schema_dict.get("relation_descriptions", {}),
                    "field_orders": schema._field_orders,
                    "entity_order": schema._entity_order,
                    "relation_order": getattr(schema, "_relation_order", []),
                    "classification_tasks": classification_tasks,
                    "entity_attribute_groups": getattr(schema, "_entity_attribute_groups", {}),
                    "entity_attribute_prompt_labels": getattr(
                        schema, "_entity_attribute_prompt_labels", {}
                    ),
                    "entity_attribute_labels": getattr(schema, "_entity_attribute_labels", set()),
                }
            else:
                schema_dict = schema
                entities = schema_dict.get("entities")
                if isinstance(entities, list):
                    schema_dict = {**schema_dict, "entities": {e: "" for e in entities}}
                classification_tasks = [c["task"] for c in schema_dict.get("classifications", [])]
                entity_order = (
                    list(schema_dict["entities"].keys())
                    if isinstance(schema_dict.get("entities"), dict)
                    else []
                )
                metadata = {
                    "field_metadata": {},
                    "entity_metadata": {},
                    "relation_metadata": {},
                    "relation_descriptions": schema_dict.get("relation_descriptions", {}),
                    "field_orders": {},
                    "entity_order": entity_order,
                    "relation_order": [],
                    "classification_tasks": classification_tasks,
                    "entity_attribute_groups": {},
                    "entity_attribute_prompt_labels": {},
                    "entity_attribute_labels": set(),
                }

            schema_dicts.append(schema_dict)
            metadata_list.append(metadata)

        return schema_dicts, metadata_list

    def _resolved_overlap_policy(self, overlap_policy: Optional[str] = None) -> Optional[str]:
        """Resolve an explicit policy while preserving architecture defaults."""
        if overlap_policy is not None:
            return normalize_overlap_policy(overlap_policy)
        if getattr(self, "architecture", "span") != "boundary":
            # ``None`` selects the historical confidence-first greedy decoder
            # for span checkpoints. Explicit ``flat``/``disallow`` uses the
            # shared architecture-neutral resolver.
            return None
        settings = getattr(self, "boundary_settings", None)
        default = getattr(settings, "overlap_policy", "disallow")
        return normalize_overlap_policy(None, default=default)

    def _metadata_overlap_policy(self, metadata: Dict[str, Any]) -> Optional[str]:
        return self._resolved_overlap_policy(metadata.get("_overlap_policy"))

    def _extract_from_batch(
        self,
        batch: PreprocessedBatch,
        threshold: float,
        metadata_list: List[Dict],
        include_confidence: bool,
        include_spans: bool,
        hidden_states: Optional[List[torch.Tensor]] = None,
    ) -> List[Dict[str, Any]]:
        """Extract from preprocessed batch (span architecture path)."""
        all_token_embs, all_schema_embs = self.processor.extract_embeddings_from_batch(
            self.encode_tokens(batch, hidden_states),
            batch.input_ids,
            batch,
        )

        # Build every span task's count-aware query vectors first, concatenate
        # them per sample, then run one factorized span-scoring pass per model
        # batch.  Classification tasks do not participate in span scoring.
        all_raw_logits, all_pred_counts = self._compute_direct_span_logits_batched(
            batch, all_token_embs, all_schema_embs
        )

        if (
            batch.input_ids.device.type in ("cuda", "mps")
            and getattr(self, "sync_collapsed_decode", True)
            and getattr(self, "strict_extraction", True)
        ):
            return self._extract_from_batch_sync_collapsed(
                batch=batch,
                all_schema_embs=all_schema_embs,
                all_raw_logits=all_raw_logits,
                all_pred_counts=all_pred_counts,
                threshold=threshold,
                metadata_list=metadata_list,
                include_confidence=include_confidence,
                include_spans=include_spans,
            )

        results = []
        for i in range(len(batch)):
            try:
                sample_result = self._extract_sample(
                    token_embs=all_token_embs[i],
                    schema_embs=all_schema_embs[i],
                    schema_tokens_list=batch.schema_tokens_list[i],
                    task_types=batch.task_types[i],
                    text_tokens=batch.text_tokens[i],
                    original_text=batch.original_texts[i],
                    schema=batch.original_schemas[i],
                    start_mapping=batch.start_mappings[i],
                    end_mapping=batch.end_mappings[i],
                    threshold=threshold,
                    metadata=metadata_list[i],
                    include_confidence=include_confidence,
                    include_spans=include_spans,
                    raw_span_logits=all_raw_logits[i],
                    pred_counts=all_pred_counts[i],
                )
                results.append(sample_result)
            except Exception:
                logger.exception("extraction failed for sample %d", i)
                if getattr(self, "strict_extraction", True):
                    raise
                results.append({})

        return results

    def _extract_from_batch_sync_collapsed(
        self,
        batch: PreprocessedBatch,
        all_schema_embs: List[List[List[torch.Tensor]]],
        all_raw_logits: List[List[Optional[torch.Tensor]]],
        all_pred_counts: List[List[int]],
        threshold: float,
        metadata_list: List[Dict],
        include_confidence: bool,
        include_spans: bool,
    ) -> List[Dict[str, Any]]:
        """Decode direct-span outputs with one grouped device transfer."""
        records: List[Dict[str, Any]] = []
        value_tensors: List[torch.Tensor] = []
        value_offset = 0

        # GPU-side sparse span thresholding: accumulate boolean hit masks and
        # scores across all standard span tasks so a single nonzero() + D2H copy
        # transfers only the surviving hits instead of the full [B, F, L, W] grid.
        sparse_masks: List[torch.Tensor] = []
        sparse_scores: List[torch.Tensor] = []
        sparse_bounds: List[Tuple[int, int, int, int, int, int]] = []  # (rec_idx, start_off, end_off, C, F, L, W) -> stored cleanly
        sparse_offset = 0

        def pack_tensor(record: Dict[str, Any], key: str, value: torch.Tensor) -> None:
            nonlocal value_offset
            element_count = value.numel()
            record[key] = (value_offset, element_count, value.shape)
            value_tensors.append(value.reshape(-1))
            value_offset += element_count

        def resolve_field_thresholds(
            schema_name: str,
            task_type: str,
            field_names: List[str],
            metadata: Dict[str, Any],
        ) -> List[float]:
            if schema_name == "entities":
                ent_meta = metadata.get("entity_metadata", {})
                return [
                    float(ent_meta[f]["threshold"])
                    if f in ent_meta and ent_meta[f].get("threshold") is not None
                    else float(threshold)
                    for f in field_names
                ]
            if task_type == "relations":
                rel_meta = metadata.get("relation_metadata", {}).get(schema_name, {})
                mt = rel_meta.get("threshold")
                rt = float(mt) if mt is not None else float(threshold)
                return [rt] * len(field_names)
            fld_meta = metadata.get("field_metadata", {})
            return [
                float(fld_meta[f"{schema_name}.{f}"]["threshold"])
                if f"{schema_name}.{f}" in fld_meta
                and fld_meta[f"{schema_name}.{f}"].get("threshold") is not None
                else float(threshold)
                for f in field_names
            ]

        for sample_index in range(len(batch)):
            schema = batch.original_schemas[sample_index]
            cls_fields: Dict[str, Any] = {}
            for struct in schema.get("json_structures", []):
                for parent, fields in struct.items():
                    for field_name, field_value in fields.items():
                        if isinstance(field_value, dict) and "choices" in field_value:
                            cls_fields[f"{parent}.{field_name}"] = field_value["choices"]

            text_len = len(batch.start_mappings[sample_index])

            for task_index, (schema_tokens, task_type) in enumerate(
                zip(
                    batch.schema_tokens_list[sample_index],
                    batch.task_types[sample_index],
                )
            ):
                if (
                    len(schema_tokens) < 4
                    or task_index >= len(all_schema_embs[sample_index])
                    or not all_schema_embs[sample_index][task_index]
                ):
                    continue

                schema_name = self._schema_result_name(
                    schema_tokens, task_type, metadata_list[sample_index]
                )

                if task_type == "classifications":
                    embs = torch.stack(all_schema_embs[sample_index][task_index])
                    computed = self._compute_classification_probabilities(
                        schema, embs, schema_tokens
                    )
                    if computed is None:
                        continue
                    resolved_name, cls_config, probabilities = computed
                    record = {
                        "kind": "classification",
                        "sample_index": sample_index,
                        "schema_name": resolved_name,
                        "classification_config": cls_config,
                    }
                    pack_tensor(record, "probabilities", probabilities)
                    records.append(record)
                    continue

                field_names = [
                    schema_tokens[index + 1]
                    for index in range(len(schema_tokens) - 1)
                    if schema_tokens[index] in ("[E]", "[C]", "[R]")
                ]
                record = {
                    "kind": "span",
                    "sample_index": sample_index,
                    "task_index": task_index,
                    "schema_name": schema_name,
                    "task_type": task_type,
                    "field_names": field_names,
                    "cls_fields": cls_fields,
                }

                if not field_names:
                    record["empty_fields"] = True
                    records.append(record)
                    continue

                predicted_count = (
                    int(all_pred_counts[sample_index][task_index])
                    if task_index < len(all_pred_counts[sample_index])
                    else 0
                )
                record["predicted_count"] = predicted_count
                raw_logits = (
                    all_raw_logits[sample_index][task_index]
                    if task_index < len(all_raw_logits[sample_index])
                    else None
                )
                record["has_logits"] = raw_logits is not None

                if predicted_count > 0 and raw_logits is not None:
                    has_attributes = bool(
                        schema_name == "entities"
                        and metadata_list[sample_index].get("entity_attribute_groups")
                    )
                    has_choices = bool(
                        task_type == "json_structures"
                        and any(f"{schema_name}.{f}" in cls_fields for f in field_names)
                    )
                    can_sparse = (
                        not has_attributes
                        and not has_choices
                        and text_len > 0
                        and raw_logits.ndim == 4
                        and raw_logits.shape[1] == len(field_names)
                        and raw_logits.shape[2] >= text_len
                    )
                    if can_sparse:
                        c_eff = 1 if schema_name == "entities" else min(predicted_count, raw_logits.shape[0])
                        scores_gpu = torch.sigmoid(raw_logits[:c_eff, :, -text_len:, :])
                        f_thresholds = resolve_field_thresholds(
                            schema_name, task_type, field_names, metadata_list[sample_index]
                        )
                        t0 = f_thresholds[0]
                        if all(t == t0 for t in f_thresholds):
                            mask_gpu = scores_gpu >= t0
                        else:
                            t_vec = torch.tensor(
                                f_thresholds, dtype=scores_gpu.dtype, device=scores_gpu.device
                            ).view(1, -1, 1, 1)
                            mask_gpu = scores_gpu >= t_vec
                        flat_s = scores_gpu.reshape(-1)
                        flat_m = mask_gpu.reshape(-1)
                        numel = flat_s.numel()
                        rec_idx = len(records)
                        sparse_scores.append(flat_s)
                        sparse_masks.append(flat_m)
                        record["sparse_shape"] = (
                            sparse_offset,
                            sparse_offset + numel,
                            int(scores_gpu.shape[0]),
                            int(scores_gpu.shape[1]),
                            int(scores_gpu.shape[2]),
                            int(scores_gpu.shape[3]),
                        )
                        sparse_bounds.append((rec_idx, sparse_offset, sparse_offset + numel))
                        sparse_offset += numel
                    else:
                        pack_tensor(record, "span_scores", torch.sigmoid(raw_logits))
                        if has_attributes:
                            pack_tensor(record, "raw_logits", raw_logits)

                records.append(record)

        # Single D2H transfer for sparse span hits across the whole batch
        sparse_hits_by_record: Dict[int, Dict[Tuple[int, int], List[Tuple[int, int, float]]]] = {}
        if sparse_masks:
            all_mask = torch.cat(sparse_masks)
            all_scores = torch.cat(sparse_scores)
            hit_flat = all_mask.nonzero(as_tuple=False).squeeze(-1)
            if hit_flat.numel() > 0:
                hit_vals = all_scores[hit_flat].float()
                hit_idx_list = hit_flat.cpu().tolist()
                hit_val_list = hit_vals.cpu().tolist()
                # Linear two-pointer scan since hit_idx_list is strictly sorted
                b_ptr = 0
                n_bounds = len(sparse_bounds)
                for flat_pos, conf in zip(hit_idx_list, hit_val_list):
                    while b_ptr < n_bounds and flat_pos >= sparse_bounds[b_ptr][2]:
                        b_ptr += 1
                    rec_idx, start_off, _ = sparse_bounds[b_ptr]
                    _, _, _, f_dim, l_dim, w_dim = records[rec_idx]["sparse_shape"]
                    local = flat_pos - start_off
                    lw = l_dim * w_dim
                    flw = f_dim * lw
                    inst = local // flw
                    rem = local - inst * flw
                    fidx = rem // lw
                    rem2 = rem - fidx * lw
                    start = rem2 // w_dim
                    width = rem2 - start * w_dim
                    sparse_hits_by_record.setdefault(rec_idx, {}).setdefault(
                        (inst, fidx), []
                    ).append((start, width, conf))

        packed_values = (
            torch.cat(value_tensors).cpu() if value_tensors else torch.empty(0)
        )
        value_tensors.clear()

        def unpack_tensor(reference: Tuple[int, int, torch.Size]) -> torch.Tensor:
            offset, element_count, shape = reference
            return packed_values[offset : offset + element_count].reshape(shape)

        results: List[Dict[str, Any]] = [{} for _ in range(len(batch))]
        for rec_idx, record in enumerate(records):
            sample_index = record["sample_index"]
            schema_name = record["schema_name"]
            if record["kind"] == "classification":
                self._decode_classification_probabilities(
                    results[sample_index],
                    schema_name,
                    record["classification_config"],
                    unpack_tensor(record["probabilities"]),
                )
                continue

            task_type = record["task_type"]
            if record.get("empty_fields"):
                results[sample_index][schema_name] = (
                    [] if schema_name == "entities" else {}
                )
                continue

            predicted_count = record["predicted_count"]
            if predicted_count <= 0 or not record["has_logits"]:
                if schema_name == "entities" or task_type == "relations":
                    results[sample_index][schema_name] = []
                else:
                    results[sample_index][schema_name] = {}
                continue

            if "sparse_shape" in record:
                self._decode_sparse_span_hits(
                    results[sample_index],
                    schema_name,
                    task_type,
                    record["field_names"],
                    sparse_hits_by_record.get(rec_idx, {}),
                    predicted_count,
                    len(batch.start_mappings[sample_index]),
                    batch.original_texts[sample_index],
                    batch.start_mappings[sample_index],
                    batch.end_mappings[sample_index],
                    metadata_list[sample_index],
                    include_confidence,
                    include_spans,
                )
                continue

            span_scores = unpack_tensor(record["span_scores"])
            raw_logits = (
                unpack_tensor(record["raw_logits"])
                if "raw_logits" in record
                else torch.empty(0)
            )
            self._decode_span_probabilities(
                results[sample_index],
                schema_name,
                task_type,
                record["field_names"],
                span_scores,
                raw_logits,
                predicted_count,
                len(batch.start_mappings[sample_index]),
                batch.text_tokens[sample_index],
                batch.original_texts[sample_index],
                batch.start_mappings[sample_index],
                batch.end_mappings[sample_index],
                threshold,
                metadata_list[sample_index],
                record["cls_fields"],
                include_confidence,
                include_spans,
            )

        return results

    def _decode_sparse_span_hits(
        self,
        results: Dict[str, Any],
        schema_name: str,
        task_type: str,
        field_names: List[str],
        hits_by_inst_field: Dict[Tuple[int, int], List[Tuple[int, int, float]]],
        predicted_count: int,
        text_len: int,
        text: str,
        start_map: List[int],
        end_map: List[int],
        metadata: Dict[str, Any],
        include_confidence: bool,
        include_spans: bool,
    ) -> None:
        """Decode pre-thresholded GPU span hits into public extraction results."""
        overlap_policy = self._metadata_overlap_policy(metadata)

        def hits_to_spans(
            raw_hits: List[Tuple[int, int, float]]
        ) -> List[Tuple[str, float, int, int]]:
            spans: List[Tuple[str, float, int, int]] = []
            for start, width, conf in raw_hits:
                end = start + width + 1
                if 0 <= start < text_len and end <= text_len:
                    try:
                        char_start = start_map[start]
                        char_end = end_map[end - 1]
                        text_span = text[char_start:char_end].strip()
                    except (IndexError, KeyError):
                        continue
                    if text_span:
                        spans.append((text_span, conf, char_start, char_end))
            return spans

        field_to_idx = {fname: idx for idx, fname in enumerate(field_names)}

        if schema_name == "entities":
            entity_results: OrderedDict[str, Any] = OrderedDict()
            ent_meta_map = metadata.get("entity_metadata", {})
            for name in metadata.get("entity_order", field_names):
                idx = field_to_idx.get(name)
                if idx is None:
                    continue
                meta = ent_meta_map.get(name, {})
                dtype = meta.get("dtype", "list")
                validators = meta.get("validators", [])
                spans = hits_to_spans(hits_by_inst_field.get((0, idx), []))
                if validators:
                    spans = [
                        s for s in spans if all(v.validate(s[0]) for v in validators)
                    ]
                spans = finalize_spans(
                    spans, dtype=dtype, overlap_policy=overlap_policy
                )
                if dtype == "list":
                    entity_results[name] = self._format_spans(
                        spans, include_confidence, include_spans, already_finalized=True
                    )
                elif spans:
                    text_val, conf, char_start, char_end = spans[0]
                    if include_spans and include_confidence:
                        entity_results[name] = {
                            "text": text_val,
                            "confidence": conf,
                            "start": char_start,
                            "end": char_end,
                        }
                    elif include_spans:
                        entity_results[name] = {
                            "text": text_val,
                            "start": char_start,
                            "end": char_end,
                        }
                    elif include_confidence:
                        entity_results[name] = {"text": text_val, "confidence": conf}
                    else:
                        entity_results[name] = text_val
                else:
                    entity_results[name] = (
                        "" if not include_spans and not include_confidence else None
                    )
            results[schema_name] = [entity_results] if entity_results else []
            return

        if task_type == "relations":
            ordered_fields = metadata.get("field_orders", {}).get(schema_name, field_names)
            instances = []
            for inst in range(predicted_count):
                values = []
                field_data = []
                for fname in ordered_fields:
                    fidx = field_to_idx.get(fname)
                    if fidx is None:
                        continue
                    spans = finalize_spans(
                        hits_to_spans(hits_by_inst_field.get((inst, fidx), [])),
                        overlap_policy=overlap_policy,
                    )
                    if spans:
                        text_val, conf, char_start, char_end = spans[0]
                        values.append(text_val)
                        field_data.append(
                            {
                                "text": text_val,
                                "confidence": conf,
                                "start": char_start,
                                "end": char_end,
                            }
                        )
                    else:
                        values.append(None)
                        field_data.append(None)
                if len(values) == 2 and values[0] and values[1]:
                    if include_spans and include_confidence:
                        instances.append({"head": field_data[0], "tail": field_data[1]})
                    elif include_spans:
                        instances.append(
                            {
                                "head": {
                                    "text": field_data[0]["text"],
                                    "start": field_data[0]["start"],
                                    "end": field_data[0]["end"],
                                },
                                "tail": {
                                    "text": field_data[1]["text"],
                                    "start": field_data[1]["start"],
                                    "end": field_data[1]["end"],
                                },
                            }
                        )
                    elif include_confidence:
                        instances.append(
                            {
                                "head": {
                                    "text": field_data[0]["text"],
                                    "confidence": field_data[0]["confidence"],
                                },
                                "tail": {
                                    "text": field_data[1]["text"],
                                    "confidence": field_data[1]["confidence"],
                                },
                            }
                        )
                    else:
                        instances.append((values[0], values[1]))
            results[schema_name] = instances
            return

        # json_structures without choices
        ordered_fields = metadata.get("field_orders", {}).get(schema_name, field_names)
        fld_meta_map = metadata.get("field_metadata", {})
        instances = []
        for inst in range(predicted_count):
            instance: OrderedDict[str, Any] = OrderedDict()
            for fname in ordered_fields:
                fidx = field_to_idx.get(fname)
                if fidx is None:
                    continue
                meta = fld_meta_map.get(f"{schema_name}.{fname}", {})
                dtype = meta.get("dtype", "list")
                validators = meta.get("validators", [])
                spans = hits_to_spans(hits_by_inst_field.get((inst, fidx), []))
                if validators:
                    spans = [
                        s for s in spans if all(v.validate(s[0]) for v in validators)
                    ]
                spans = finalize_spans(
                    spans, dtype=dtype, overlap_policy=overlap_policy
                )
                if dtype == "list":
                    instance[fname] = self._format_spans(
                        spans, include_confidence, include_spans, already_finalized=True
                    )
                elif spans:
                    text_val, conf, char_start, char_end = spans[0]
                    if include_spans and include_confidence:
                        instance[fname] = {
                            "text": text_val,
                            "confidence": conf,
                            "start": char_start,
                            "end": char_end,
                        }
                    elif include_spans:
                        instance[fname] = {
                            "text": text_val,
                            "start": char_start,
                            "end": char_end,
                        }
                    elif include_confidence:
                        instance[fname] = {"text": text_val, "confidence": conf}
                    else:
                        instance[fname] = text_val
                else:
                    instance[fname] = None
            if any(v is not None and v != [] for v in instance.values()):
                instances.append(instance)
        results[schema_name] = instances

    def _compute_direct_span_logits_batched(
        self,
        batch: PreprocessedBatch,
        all_token_embs: List[torch.Tensor],
        all_schema_embs: List[List[List[torch.Tensor]]],
    ) -> Tuple[List[List[Optional[torch.Tensor]]], List[List[int]]]:
        """Compute direct logits for every non-classification schema in a batch.

        Query vectors from all span tasks belonging to the same sample are
        concatenated so token-side span projections are computed only once.
        Returned logits are restored to the legacy ``[count, fields, L, W]``
        layout expected by the decoders.
        """
        batch_size = len(batch)
        raw_logits: List[List[Optional[torch.Tensor]]] = [
            [None] * len(batch.task_types[i]) for i in range(batch_size)
        ]
        pred_counts: List[List[int]] = [
            [0] * len(batch.task_types[i]) for i in range(batch_size)
        ]

        # Batch the count head across every span task to avoid per-schema device
        # synchronizations while preserving the same pointwise count network.
        # An entity schema is always one instance: training never supervises
        # the count head on entity schemas, so its prediction there is not
        # used. Otherwise a large label set can tip it to zero and drop every
        # entity label.
        count_records = []
        count_inputs = []
        for sample_idx in range(batch_size):
            if all_token_embs[sample_idx].numel() == 0:
                continue
            for task_idx, task_type in enumerate(batch.task_types[sample_idx]):
                if task_type == "classifications":
                    continue
                if task_idx >= len(all_schema_embs[sample_idx]):
                    continue
                schema_emb_list = all_schema_embs[sample_idx][task_idx]
                schema_tokens = batch.schema_tokens_list[sample_idx][task_idx]
                if not schema_emb_list or len(schema_tokens) < 4:
                    continue
                if not any(
                    schema_tokens[j] in ("[E]", "[C]", "[R]")
                    for j in range(len(schema_tokens) - 1)
                ):
                    continue

                embs = torch.stack(schema_emb_list)
                count_records.append((sample_idx, task_idx, embs))
                if task_type != "entities":
                    count_inputs.append(embs[0])

        if count_inputs:
            counts = iter(self.count_pred(torch.stack(count_inputs)).argmax(dim=-1).tolist())
        else:
            counts = iter(())

        # Build count-aware structural queries and concatenate them by sample.
        # Group by field count M to run count_embed in batched GPU calls instead
        # of one sequential call per (sample, task).
        query_chunks: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        query_slices: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
        query_offsets = [0] * batch_size

        active_items = []
        for sample_idx, task_idx, embs in count_records:
            if batch.task_types[sample_idx][task_idx] == "entities":
                pred_count = 1
            else:
                pred_count = int(next(counts))
            pred_counts[sample_idx][task_idx] = pred_count
            if pred_count <= 0:
                continue
            field_embs = embs[1:]
            if field_embs.numel() == 0:
                continue
            active_items.append((sample_idx, task_idx, field_embs, pred_count))

        struct_projs: List[Optional[torch.Tensor]] = [None] * len(active_items)
        count_embed_orig = (
            getattr(self.count_embed, "_orig_mod", self.count_embed) if active_items else None
        )
        can_batch_count_embed = hasattr(count_embed_orig, "forward_batched")
        if can_batch_count_embed and len(active_items) > 1:
            groups_by_m: Dict[int, List[int]] = {}
            for item_idx, (_, _, field_embs, _) in enumerate(active_items):
                groups_by_m.setdefault(field_embs.shape[0], []).append(item_idx)

            for m_size, item_indices in groups_by_m.items():
                if len(item_indices) == 1:
                    idx0 = item_indices[0]
                    _, _, field_embs, eff_c = active_items[idx0]
                    struct_projs[idx0] = self.count_embed(field_embs, eff_c)
                else:
                    max_c = max(active_items[i][3] for i in item_indices)
                    stacked = torch.stack([active_items[i][2] for i in item_indices], dim=0)
                    batched_out = count_embed_orig.forward_batched(stacked, max_c)
                    for g_pos, idx_i in enumerate(item_indices):
                        eff_c = active_items[idx_i][3]
                        struct_projs[idx_i] = batched_out[g_pos, :eff_c]
        else:
            for item_idx, (_, _, field_embs, eff_c) in enumerate(active_items):
                struct_projs[item_idx] = self.count_embed(field_embs, eff_c)

        for (sample_idx, task_idx, _, _), struct_proj in zip(active_items, struct_projs):
            if struct_proj is None or struct_proj.numel() == 0:
                continue

            count_dim, field_dim, hidden = struct_proj.shape
            flat_queries = struct_proj.reshape(count_dim * field_dim, hidden)
            start = query_offsets[sample_idx]
            stop = start + flat_queries.shape[0]
            query_offsets[sample_idx] = stop
            query_chunks[sample_idx].append(flat_queries)
            query_slices[(sample_idx, task_idx)] = (
                start, stop, count_dim, field_dim
            )

        active_indices = [i for i, chunks in enumerate(query_chunks) if chunks]
        if not active_indices:
            return raw_logits, pred_counts

        active_tokens = [all_token_embs[i] for i in active_indices]
        active_queries = [torch.cat(query_chunks[i], dim=0) for i in active_indices]
        direct_logits = self.compute_span_scores_batched(
            active_tokens, active_queries, mask_invalid=True
        )

        logits_by_sample = dict(zip(active_indices, direct_logits))
        for (sample_idx, task_idx), (start, stop, count_dim, field_dim) in query_slices.items():
            task_logits = logits_by_sample[sample_idx][start:stop]
            raw_logits[sample_idx][task_idx] = task_logits.reshape(
                count_dim, field_dim, task_logits.shape[-2], task_logits.shape[-1]
            )

        return raw_logits, pred_counts

    def _extract_sample(
        self,
        token_embs: torch.Tensor,
        schema_embs: List[List[torch.Tensor]],
        schema_tokens_list: List[List[str]],
        task_types: List[str],
        text_tokens: List[str],
        original_text: str,
        schema: Dict,
        start_mapping: List[int],
        end_mapping: List[int],
        threshold: float,
        metadata: Dict,
        include_confidence: bool,
        include_spans: bool,
        raw_span_logits: Optional[List[Optional[torch.Tensor]]] = None,
        pred_counts: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Extract from single sample using precomputed direct span logits."""
        results = {}
        raw_span_logits = raw_span_logits or [None] * len(task_types)
        pred_counts = pred_counts or [0] * len(task_types)

        cls_fields = {}
        for struct in schema.get("json_structures", []):
            for parent, fields in struct.items():
                for fname, fval in fields.items():
                    if isinstance(fval, dict) and "choices" in fval:
                        cls_fields[f"{parent}.{fname}"] = fval["choices"]

        text_len = len(start_mapping)

        for i, (schema_tokens, task_type) in enumerate(zip(schema_tokens_list, task_types)):
            if len(schema_tokens) < 4 or not schema_embs[i]:
                continue

            schema_name = self._schema_result_name(schema_tokens, task_type, metadata)
            embs = torch.stack(schema_embs[i])

            if task_type == "classifications":
                self._extract_classification_result(
                    results, schema_name, schema, embs, schema_tokens
                )
            else:
                self._extract_span_result(
                    results, schema_name, task_type, raw_span_logits[i],
                    pred_counts[i], schema_tokens, text_tokens, text_len,
                    original_text, start_mapping, end_mapping, threshold,
                    metadata, cls_fields, include_confidence, include_spans,
                )

        return results

    @staticmethod
    def _schema_result_name(
        schema_tokens: List[str], task_type: str, metadata: Dict
    ) -> str:
        """Name a task's result from its prompt token.

        A described relation's prompt is ``"<name>: <description>"``; its
        result is keyed by the relation name alone.
        """
        name = schema_tokens[2].split(" [DESCRIPTION] ")[0]
        if task_type == "relations":
            for relation, description in metadata.get("relation_descriptions", {}).items():
                if description and name == f"{relation}: {description}":
                    return relation
        return name

    @staticmethod
    def _resolve_classification_config(
        prompt_str: str, classifications: List[Dict]
    ) -> Optional[Dict]:
        """Find the classification config that owns ``prompt_str``."""
        best = None
        for config in classifications:
            task = config.get("task", "")
            if not task or not prompt_str.startswith(task):
                continue
            rest = prompt_str[len(task) :]
            if rest == "" or rest[0] in (":", " "):
                if best is None or len(task) > len(best.get("task", "")):
                    best = config
        if best is None:
            best = next(
                (c for c in classifications if prompt_str.startswith(c.get("task", ""))), None
            )
        return best

    def _extract_classification_result(
        self,
        results: Dict,
        schema_name: str,
        schema: Dict,
        embs: torch.Tensor,
        schema_tokens: List[str],
        temperature: float = 1.0,
    ):
        """Extract classification result."""
        computed = self._compute_classification_probabilities(
            schema, embs, schema_tokens, temperature
        )
        if computed is None:
            return
        schema_name, cls_config, probs = computed
        self._decode_classification_probabilities(
            results, schema_name, cls_config, probs
        )

    def _compute_classification_probabilities(
        self,
        schema: Dict,
        embs: torch.Tensor,
        schema_tokens: List[str],
        temperature: float = 1.0,
    ) -> Optional[Tuple[str, Dict, torch.Tensor]]:
        """Compute classification probabilities without reading device values."""
        prompt_str = schema_tokens[2]
        cls_config = self._resolve_classification_config(
            prompt_str, schema.get("classifications", [])
        )
        if cls_config is None:
            return None
        schema_name = cls_config["task"]

        cls_embeds = embs[1:]
        if temperature <= 0:
            raise ValueError("classification temperature must be > 0")
        logits = self.classifier(cls_embeds).squeeze(-1) / temperature

        activation = cls_config.get("class_act", "auto")
        is_multi = cls_config.get("multi_label", False)

        if activation == "sigmoid":
            probs = torch.sigmoid(logits)
        elif activation == "softmax":
            probs = torch.softmax(logits, dim=-1)
        else:
            probs = torch.sigmoid(logits) if is_multi else torch.softmax(logits, dim=-1)

        return schema_name, cls_config, probs

    @staticmethod
    def _decode_classification_probabilities(
        results: Dict,
        schema_name: str,
        cls_config: Dict,
        probs: torch.Tensor,
    ) -> None:
        """Decode precomputed probabilities on either CPU or an accelerator."""
        labels = cls_config["labels"]
        cls_threshold = cls_config.get("cls_threshold", 0.5)
        is_multi = cls_config.get("multi_label", False)

        if is_multi:
            chosen = [
                (labels[j], probs[j].item())
                for j in range(len(labels))
                if probs[j].item() >= cls_threshold
            ]
            if not chosen:
                best = int(torch.argmax(probs).item())
                chosen = [(labels[best], probs[best].item())]
            top_k = cls_config.get("top_k")
            if top_k is not None:
                chosen = sorted(chosen, key=lambda pair: pair[1], reverse=True)[:top_k]
            results[schema_name] = chosen
        else:
            best = int(torch.argmax(probs).item())
            results[schema_name] = (labels[best], probs[best].item())

    def _extract_span_result(
        self,
        results: Dict,
        schema_name: str,
        task_type: str,
        raw_logits: Optional[torch.Tensor],
        pred_count: int,
        schema_tokens: List[str],
        text_tokens: List[str],
        text_len: int,
        original_text: str,
        start_mapping: List[int],
        end_mapping: List[int],
        threshold: float,
        metadata: Dict,
        cls_fields: Dict,
        include_confidence: bool,
        include_spans: bool,
    ):
        """Decode precomputed direct span logits for one schema task."""
        field_names = []
        for j in range(len(schema_tokens) - 1):
            if schema_tokens[j] in ("[E]", "[C]", "[R]"):
                field_names.append(schema_tokens[j + 1])

        if not field_names:
            results[schema_name] = [] if schema_name == "entities" else {}
            return

        if pred_count <= 0 or raw_logits is None:
            if schema_name == "entities":
                results[schema_name] = []
            elif task_type == "relations":
                results[schema_name] = []
            else:
                results[schema_name] = {}
            return

        span_scores = torch.sigmoid(raw_logits)

        self._decode_span_probabilities(
            results,
            schema_name,
            task_type,
            field_names,
            span_scores,
            raw_logits,
            pred_count,
            text_len,
            text_tokens,
            original_text,
            start_mapping,
            end_mapping,
            threshold,
            metadata,
            cls_fields,
            include_confidence,
            include_spans,
        )

    def _decode_span_probabilities(
        self,
        results: Dict,
        schema_name: str,
        task_type: str,
        field_names: List[str],
        span_scores: torch.Tensor,
        raw_logits: torch.Tensor,
        pred_count: int,
        text_len: int,
        text_tokens: List[str],
        original_text: str,
        start_mapping: List[int],
        end_mapping: List[int],
        threshold: float,
        metadata: Dict,
        cls_fields: Dict,
        include_confidence: bool,
        include_spans: bool,
    ) -> None:
        """Decode precomputed span probabilities without running model layers."""
        if schema_name == "entities":
            if metadata.get("entity_attribute_groups"):
                results[schema_name] = self._extract_entities_with_attributes(
                    field_names,
                    span_scores,
                    raw_logits,
                    text_len,
                    original_text,
                    start_mapping,
                    end_mapping,
                    threshold,
                    metadata,
                    include_confidence,
                    include_spans,
                )
            else:
                results[schema_name] = self._extract_entities(
                    field_names,
                    span_scores,
                    text_len,
                    text_tokens,
                    original_text,
                    start_mapping,
                    end_mapping,
                    threshold,
                    metadata,
                    include_confidence,
                    include_spans,
                )
        elif task_type == "relations":
            results[schema_name] = self._extract_relations(
                schema_name,
                field_names,
                span_scores,
                pred_count,
                text_len,
                text_tokens,
                original_text,
                start_mapping,
                end_mapping,
                threshold,
                metadata,
                include_confidence,
                include_spans,
            )
        else:
            results[schema_name] = self._extract_structures(
                schema_name,
                field_names,
                span_scores,
                pred_count,
                text_len,
                text_tokens,
                original_text,
                start_mapping,
                end_mapping,
                threshold,
                metadata,
                cls_fields,
                include_confidence,
                include_spans,
            )

    def _extract_entities(
        self,
        entity_names: List[str],
        span_scores: torch.Tensor,
        text_len: int,
        text_tokens: List[str],
        text: str,
        start_map: List[int],
        end_map: List[int],
        threshold: float,
        metadata: Dict,
        include_confidence: bool,
        include_spans: bool,
    ) -> List[Dict]:
        """Extract entity results."""
        scores = span_scores[0, :, -text_len:]
        entity_results = OrderedDict()

        for name in metadata.get("entity_order", entity_names):
            if name not in entity_names:
                continue

            idx = entity_names.index(name)
            meta = metadata.get("entity_metadata", {}).get(name, {})
            meta_threshold = meta.get("threshold")
            dtype = meta.get("dtype", "list")
            validators = meta.get("validators", [])

            entity_scores = scores[idx]
            ent_threshold = float(meta_threshold) if meta_threshold is not None else threshold

            spans = self._find_spans(
                entity_scores, ent_threshold, text_len, text, start_map, end_map
            )
            if validators:
                spans = [
                    span
                    for span in spans
                    if all(validator.validate(span[0]) for validator in validators)
                ]
            spans = finalize_spans(
                spans, dtype=dtype, overlap_policy=self._metadata_overlap_policy(metadata)
            )

            if dtype == "list":
                entity_results[name] = self._format_spans(
                    spans, include_confidence, include_spans, already_finalized=True
                )
            elif spans:
                text_val, conf, char_start, char_end = spans[0]
                if include_spans and include_confidence:
                    entity_results[name] = {
                        "text": text_val,
                        "confidence": conf,
                        "start": char_start,
                        "end": char_end,
                    }
                elif include_spans:
                    entity_results[name] = {"text": text_val, "start": char_start, "end": char_end}
                elif include_confidence:
                    entity_results[name] = {"text": text_val, "confidence": conf}
                else:
                    entity_results[name] = text_val
            else:
                entity_results[name] = "" if not include_spans and not include_confidence else None

        return [entity_results] if entity_results else []

    def _extract_entities_with_attributes(
        self,
        entity_names: List[str],
        span_scores: torch.Tensor,
        raw_logits: torch.Tensor,
        text_len: int,
        text: str,
        start_map: List[int],
        end_map: List[int],
        threshold: float,
        metadata: Dict,
        include_confidence: bool,
        include_spans: bool,
    ) -> List[Dict]:
        """Extract content entities and attach configured attribute values."""
        groups = metadata.get("entity_attribute_groups", {})
        prompt_labels = metadata.get("entity_attribute_prompt_labels", {})
        attribute_labels = metadata.get("entity_attribute_labels", set())
        group_indices: Dict[str, Any] = {}
        for group_name, group in groups.items():
            present = [
                (label, entity_names.index(prompt_labels.get(label, label)))
                for label in group.labels
                if prompt_labels.get(label, label) in entity_names
            ]
            if present:
                labels, indices = zip(*present)
                group_indices[group_name] = (
                    list(labels),
                    torch.tensor(indices, device=raw_logits.device),
                    group,
                )

        content_names = [name for name in entity_names if name not in attribute_labels]
        scores = span_scores[0, :, -text_len:]
        logits = raw_logits[0, :, -text_len:]
        entity_results = OrderedDict()

        for name in metadata.get("entity_order", content_names):
            if name not in content_names:
                continue
            index = entity_names.index(name)
            meta = metadata.get("entity_metadata", {}).get(name, {})
            configured_threshold = meta.get("threshold")
            validators = meta.get("validators", [])

            entity_scores = scores[index]
            entity_threshold = (
                float(configured_threshold) if configured_threshold is not None else threshold
            )

            starts, widths = torch.where(entity_scores >= entity_threshold)
            found: List[Dict[str, Any]] = []
            for start, width in zip(starts.tolist(), widths.tolist()):
                end = start + width + 1
                if not (0 <= start < text_len and end <= text_len):
                    continue
                try:
                    char_start, char_end = start_map[start], end_map[end - 1]
                    span_text = text[char_start:char_end].strip()
                except (IndexError, KeyError):
                    continue
                if not span_text or (
                    validators
                    and not all(validator.validate(span_text) for validator in validators)
                ):
                    continue
                found.append(
                    {
                        "text": span_text,
                        "confidence": float(entity_scores[start, width].item()),
                        "start": char_start,
                        "end": char_end,
                        **self._assign_entity_attributes(logits, start, width, group_indices, name),
                    }
                )

            surviving = finalize_spans(
                [(item["text"], item["confidence"], item["start"], item["end"]) for item in found],
                dtype=meta.get("dtype", "list"),
                overlap_policy=self._metadata_overlap_policy(metadata),
            )
            found_by_span = {(item["start"], item["end"]): item for item in found}
            formatted = [
                self._format_attributed_entity(
                    found_by_span[(start, end)], include_confidence, include_spans
                )
                for _, _, start, end in surviving
            ]
            entity_results[name] = (
                formatted
                if meta.get("dtype", "list") == "list"
                else (formatted[0] if formatted else None)
            )

        return [entity_results] if entity_results else []

    @staticmethod
    def _assign_entity_attributes(
        logits: torch.Tensor,
        start: int,
        width: int,
        group_indices: Dict[str, Any],
        entity_name: str,
    ) -> Dict[str, Any]:
        assigned: Dict[str, Any] = {}
        for group_name, (labels, indices, group) in group_indices.items():
            if group.applies_to is not None and entity_name not in group.applies_to:
                continue
            values = logits[indices, start, width]
            if group.multi_label:
                probabilities = torch.sigmoid(values)
                assigned[group_name] = [
                    {"label": labels[i], "confidence": probabilities[i].item()}
                    for i in range(len(labels))
                    if probabilities[i].item() >= group.threshold
                ]
            else:
                probabilities = torch.softmax(values, dim=-1)
                best = int(probabilities.argmax())
                assigned[group_name] = {
                    "label": labels[best],
                    "confidence": probabilities[best].item(),
                }
        return assigned

    @staticmethod
    def _dedupe_attributed_entities(found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        found.sort(key=lambda item: item["confidence"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for item in found:
            if not any(
                not (item["end"] <= other["start"] or item["start"] >= other["end"])
                for other in kept
            ):
                kept.append(item)
        return kept

    @classmethod
    def _format_attributed_entity(
        cls, entity: Dict[str, Any], include_confidence: bool, include_spans: bool
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {"text": entity["text"]}
        if include_confidence:
            result["confidence"] = entity["confidence"]
        if include_spans:
            result["start"] = entity["start"]
            result["end"] = entity["end"]
        result.update(
            (key, value) for key, value in entity.items() if key not in cls._ENTITY_RESULT_KEYS
        )
        return result

    def _extract_relations(
        self,
        rel_name: str,
        field_names: List[str],
        span_scores: torch.Tensor,
        count: int,
        text_len: int,
        text_tokens: List[str],
        text: str,
        start_map: List[int],
        end_map: List[int],
        threshold: float,
        metadata: Dict,
        include_confidence: bool,
        include_spans: bool,
    ) -> List[Union[Tuple[str, str], Dict]]:
        """Extract relation results with optional confidence and position info."""
        instances = []

        rel_threshold = threshold
        if rel_name in metadata.get("relation_metadata", {}):
            meta_threshold = metadata["relation_metadata"][rel_name].get("threshold")
            rel_threshold = meta_threshold if meta_threshold is not None else threshold

        ordered_fields = metadata.get("field_orders", {}).get(rel_name, field_names)

        for inst in range(count):
            scores = span_scores[inst, :, -text_len:]
            values = []
            field_data = []

            for fname in ordered_fields:
                if fname not in field_names:
                    continue
                fidx = field_names.index(fname)
                spans = self._find_spans(
                    scores[fidx], rel_threshold, text_len, text, start_map, end_map
                )
                spans = finalize_spans(
                    spans, overlap_policy=self._metadata_overlap_policy(metadata)
                )

                if spans:
                    text_val, conf, char_start, char_end = spans[0]
                    values.append(text_val)
                    field_data.append(
                        {"text": text_val, "confidence": conf, "start": char_start, "end": char_end}
                    )
                else:
                    values.append(None)
                    field_data.append(None)

            if len(values) == 2 and values[0] and values[1]:
                if include_spans and include_confidence:
                    instances.append({"head": field_data[0], "tail": field_data[1]})
                elif include_spans:
                    instances.append(
                        {
                            "head": {
                                "text": field_data[0]["text"],
                                "start": field_data[0]["start"],
                                "end": field_data[0]["end"],
                            },
                            "tail": {
                                "text": field_data[1]["text"],
                                "start": field_data[1]["start"],
                                "end": field_data[1]["end"],
                            },
                        }
                    )
                elif include_confidence:
                    instances.append(
                        {
                            "head": {
                                "text": field_data[0]["text"],
                                "confidence": field_data[0]["confidence"],
                            },
                            "tail": {
                                "text": field_data[1]["text"],
                                "confidence": field_data[1]["confidence"],
                            },
                        }
                    )
                else:
                    instances.append((values[0], values[1]))

        return instances

    def _extract_structures(
        self,
        struct_name: str,
        field_names: List[str],
        span_scores: torch.Tensor,
        count: int,
        text_len: int,
        text_tokens: List[str],
        text: str,
        start_map: List[int],
        end_map: List[int],
        threshold: float,
        metadata: Dict,
        cls_fields: Dict,
        include_confidence: bool,
        include_spans: bool,
    ) -> List[Dict]:
        """Extract structure results with optional position tracking."""
        instances = []
        ordered_fields = metadata.get("field_orders", {}).get(struct_name, field_names)

        for inst in range(count):
            scores = span_scores[inst, :, -text_len:]
            instance = OrderedDict()

            for fname in ordered_fields:
                if fname not in field_names:
                    continue

                fidx = field_names.index(fname)
                field_key = f"{struct_name}.{fname}"
                meta = metadata.get("field_metadata", {}).get(field_key, {})
                meta_threshold = meta.get("threshold")
                field_threshold = meta_threshold if meta_threshold is not None else threshold
                dtype = meta.get("dtype", "list")
                validators = meta.get("validators", [])

                if field_key in cls_fields:
                    choices = cls_fields[field_key]
                    prefix_scores = span_scores[inst, fidx, :-text_len]

                    if dtype == "list":
                        selected = []
                        seen = set()
                        for choice in choices:
                            if choice in seen:
                                continue
                            idx = self._find_choice_idx(choice, text_tokens[:-text_len])
                            if idx >= 0 and idx < prefix_scores.shape[0]:
                                score = prefix_scores[idx, 0].item()
                                if score >= field_threshold:
                                    if include_confidence:
                                        selected.append({"text": choice, "confidence": score})
                                    else:
                                        selected.append(choice)
                                    seen.add(choice)
                        instance[fname] = selected
                    else:
                        best = None
                        best_score = -1.0
                        for choice in choices:
                            idx = self._find_choice_idx(choice, text_tokens[:-text_len])
                            if idx >= 0 and idx < prefix_scores.shape[0]:
                                score = prefix_scores[idx, 0].item()
                                if score > best_score:
                                    best_score = score
                                    best = choice
                        if best and best_score >= field_threshold:
                            if include_confidence:
                                instance[fname] = {"text": best, "confidence": best_score}
                            else:
                                instance[fname] = best
                        else:
                            instance[fname] = None
                else:
                    spans = self._find_spans(
                        scores[fidx], field_threshold, text_len, text, start_map, end_map
                    )

                    if validators:
                        spans = [s for s in spans if all(v.validate(s[0]) for v in validators)]
                    spans = finalize_spans(
                        spans, dtype=dtype, overlap_policy=self._metadata_overlap_policy(metadata)
                    )

                    if dtype == "list":
                        instance[fname] = self._format_spans(
                            spans, include_confidence, include_spans, already_finalized=True
                        )
                    else:
                        if spans:
                            text_val, conf, char_start, char_end = spans[0]

                            if include_spans and include_confidence:
                                instance[fname] = {
                                    "text": text_val,
                                    "confidence": conf,
                                    "start": char_start,
                                    "end": char_end,
                                }
                            elif include_spans:
                                instance[fname] = {
                                    "text": text_val,
                                    "start": char_start,
                                    "end": char_end,
                                }
                            elif include_confidence:
                                instance[fname] = {"text": text_val, "confidence": conf}
                            else:
                                instance[fname] = text_val
                        else:
                            instance[fname] = None

            if any(v is not None and v != [] for v in instance.values()):
                instances.append(instance)

        return instances

    def _find_spans(
        self,
        scores: torch.Tensor,
        threshold: float,
        text_len: int,
        text: str,
        start_map: List[int],
        end_map: List[int],
    ) -> List[Tuple[str, float, int, int]]:
        """Find valid spans above threshold. Returns (text, confidence, char_start, char_end)."""
        if (
            FAST_CORE is not None
            and scores.device.type == "cpu"
            and scores.ndim == 2
            and scores.dtype in (torch.float32, torch.float16)
        ):
            starts_l, ends_l, confs_l = FAST_CORE.find_spans_2d(
                scores.detach().numpy(), float(threshold), int(text_len)
            )
            spans = []
            map_len = len(start_map)
            end_map_len = len(end_map)
            for start, end, conf in zip(starts_l, ends_l, confs_l):
                if start < map_len and end - 1 < end_map_len:
                    char_start = start_map[start]
                    char_end = end_map[end - 1]
                    text_span = text[char_start:char_end].strip()
                    if text_span:
                        spans.append((text_span, conf, char_start, char_end))
            return spans

        valid = torch.where(scores >= threshold)
        starts, widths = valid
        if starts.numel() == 0:
            return []

        confs = scores[starts, widths].tolist()
        spans = []
        for start, width, conf in zip(starts.tolist(), widths.tolist(), confs):
            end = start + width + 1
            if 0 <= start < text_len and end <= text_len:
                try:
                    char_start = start_map[start]
                    char_end = end_map[end - 1]
                    text_span = text[char_start:char_end].strip()
                except (IndexError, KeyError):
                    continue

                if text_span:
                    spans.append((text_span, conf, char_start, char_end))

        return spans

    def _format_spans(
        self,
        spans: List[Tuple],
        include_confidence: bool,
        include_spans: bool = False,
        already_finalized: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Union[List[str], List[Dict], List[Tuple]]:
        """Format entity spans after canonical overlap decoding."""
        if not spans:
            return []
        if already_finalized:
            selected = spans
        else:
            selected = finalize_spans(
                spans, overlap_policy=self._resolved_overlap_policy(overlap_policy)
            )

        if include_spans and include_confidence:
            return [
                {"text": s[0], "confidence": s[1], "start": s[2], "end": s[3]} for s in selected
            ]
        elif include_spans:
            return [{"text": s[0], "start": s[2], "end": s[3]} for s in selected]
        elif include_confidence:
            return [{"text": s[0], "confidence": s[1]} for s in selected]
        else:
            return [s[0] for s in selected]

    def _find_choice_idx(self, choice: str, tokens: List[str]) -> int:
        """Find index of choice in tokens."""
        choice_lower = choice.lower()
        for i, tok in enumerate(tokens):
            if tok.lower() == choice_lower:
                return i
        return -1

    # =========================================================================
    # Result Formatting
    # =========================================================================

    def format_results(
        self,
        results: Dict,
        include_confidence: bool = False,
        requested_relations: Optional[List[str]] = None,
        classification_tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Format extraction results."""
        return format_results(
            results,
            include_confidence=include_confidence,
            requested_relations=requested_relations,
            classification_tasks=classification_tasks,
        )

    def _format_entity_dict(self, entities: Dict, include_confidence: bool) -> Dict:
        return format_entity_dict(entities, include_confidence)

    def _format_struct(self, struct: Dict, include_confidence: bool) -> Dict:
        return format_struct(struct, include_confidence)

    # =========================================================================
    # Convenience Methods (route through batch)
    # =========================================================================

    def extract(
        self,
        text: str,
        schema,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract from single text."""
        return self.batch_extract(
            [text],
            schema,
            1,
            threshold,
            0,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )[0]

    def extract_long(
        self,
        text: str,
        schema,
        threshold: float = 0.5,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        batch_size: int = 8,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract from a long document with overlapping word chunks."""
        return self.batch_extract_long(
            [text],
            schema,
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            overlap_policy=overlap_policy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )[0]

    def batch_extract_long(
        self,
        texts: List[str],
        schemas: Union[Schema, List[Schema], Dict, List[Dict]],
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract from long documents by scanning overlapping word chunks."""
        if not format_results:
            raise ValueError("batch_extract_long currently requires format_results=True")
        if not texts:
            return []

        if isinstance(schemas, list):
            if len(schemas) != len(texts):
                raise ValueError(f"Schema count ({len(schemas)}) != text count ({len(texts)})")
            schema_list = schemas
        else:
            schema_list = [schemas] * len(texts)

        all_chunk_texts: List[str] = []
        all_chunk_schemas: List[Any] = []
        doc_chunks = []
        doc_chunk_counts: List[int] = []

        for text, schema in zip(texts, schema_list):
            chunks = split_text_into_chunks(
                text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                word_splitter=word_splitter_from(self),
            )
            doc_chunks.append(chunks)
            doc_chunk_counts.append(len(chunks))
            for chunk in chunks:
                all_chunk_texts.append(chunk.text)
                all_chunk_schemas.append(schema)

        chunk_results = self.batch_extract(
            all_chunk_texts,
            all_chunk_schemas,
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=True,
            include_confidence=True,
            include_spans=True,
            max_len=chunk_size,
            overlap_policy=overlap_policy,
        )

        merged_results: List[Dict[str, Any]] = []
        offset = 0
        for text, schema, chunks, count in zip(texts, schema_list, doc_chunks, doc_chunk_counts):
            results_for_doc = chunk_results[offset : offset + count]
            merged_results.append(
                merge_chunk_results(
                    text,
                    chunks,
                    results_for_doc,
                    include_confidence=include_confidence,
                    include_spans=include_spans,
                    scalar_entity_labels=self._scalar_entity_labels(schema),
                    overlap_policy=self._resolved_overlap_policy(overlap_policy),
                    classifications=(
                        schema.build() if hasattr(schema, "build") else schema
                    ).get("classifications", []),
                )
            )
            offset += count

        return merged_results

    @staticmethod
    def _scalar_entity_labels(schema) -> set:
        """Names of entity types declared with a non-list dtype."""
        entity_metadata = getattr(schema, "_entity_metadata", None)
        if not isinstance(entity_metadata, dict):
            return set()
        return {
            name
            for name, meta in entity_metadata.items()
            if isinstance(meta, dict) and meta.get("dtype", "list") != "list"
        }

    def extract_entities(
        self,
        text: str,
        entity_types,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract entities from text."""
        schema = self.create_schema().entities(entity_types)
        return self.extract(
            text,
            schema,
            threshold,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def extract_entities_long(
        self,
        text: str,
        entity_types,
        threshold: float = 0.5,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        batch_size: int = 8,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract entities from a long document with overlapping word chunks."""
        schema = self.create_schema().entities(entity_types)
        return self.extract_long(
            text,
            schema,
            threshold=threshold,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            overlap_policy=overlap_policy,
        )

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types,
        batch_size: int = 8,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract entities."""
        schema = self.create_schema().entities(entity_types)
        return self.batch_extract(
            texts,
            schema,
            batch_size,
            threshold,
            0,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def batch_extract_entities_long(
        self,
        texts: List[str],
        entity_types,
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract entities from long documents with overlapping word chunks."""
        schema = self.create_schema().entities(entity_types)
        return self.batch_extract_long(
            texts,
            schema,
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap_policy=overlap_policy,
        )

    def classify_text(
        self,
        text: str,
        tasks: Dict,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Classify text."""
        schema = self._classification_schema(tasks)
        return self.extract(
            text,
            schema,
            threshold,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def batch_classify_text(
        self,
        texts: List[str],
        tasks: Dict,
        batch_size: int = 8,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch classify texts."""
        schema = self._classification_schema(tasks)
        return self.batch_extract(
            texts,
            schema,
            batch_size,
            threshold,
            0,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def classify_text_long(
        self,
        text: str,
        tasks: Dict,
        threshold: float = 0.5,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        batch_size: int = 8,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Classify a long document and merge chunk-level decisions."""
        return self.extract_long(
            text,
            self._classification_schema(tasks),
            threshold=threshold,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            overlap_policy=overlap_policy,
        )

    def batch_classify_text_long(
        self,
        texts: List[str],
        tasks: Dict,
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Classify long documents and merge each document independently."""
        return self.batch_extract_long(
            texts,
            self._classification_schema(tasks),
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap_policy=overlap_policy,
        )

    def _classification_schema(self, tasks: Dict) -> Schema:
        schema = self.create_schema()
        for name, config in tasks.items():
            if isinstance(config, dict) and "labels" in config:
                cfg = config.copy()
                labels = cfg.pop("labels")
                schema.classification(name, labels, **cfg)
            else:
                schema.classification(name, config)
        return schema

    def extract_json(
        self,
        text: str,
        structures: Dict,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract structured data."""
        return self.extract(
            text,
            self._json_schema(structures),
            threshold,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def batch_extract_json(
        self,
        texts: List[str],
        structures: Dict,
        batch_size: int = 8,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract structured data."""
        return self.batch_extract(
            texts,
            self._json_schema(structures),
            batch_size,
            threshold,
            0,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def extract_json_long(
        self,
        text: str,
        structures: Dict,
        threshold: float = 0.5,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        batch_size: int = 8,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract structured data from a long document."""
        return self.extract_long(
            text,
            self._json_schema(structures),
            threshold=threshold,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            overlap_policy=overlap_policy,
        )

    def batch_extract_json_long(
        self,
        texts: List[str],
        structures: Dict,
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract structured data from long documents."""
        return self.batch_extract_long(
            texts,
            self._json_schema(structures),
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap_policy=overlap_policy,
        )

    def _json_schema(self, structures: Dict) -> Schema:
        schema = self.create_schema()
        record_mode = "natural" if getattr(self, "enable_records", False) else None
        for parent, fields in structures.items():
            # Boundary checkpoints with an Instance Formation head should use
            # it for the public JSON convenience API. The first declared field
            # becomes the natural anchor, matching the documented schema order.
            # Explicit ``Schema.structure(..., mode=None)`` remains available
            # when callers intentionally want the legacy aggregate decoder.
            builder = schema.structure(parent, mode=record_mode)
            for spec in fields:
                name, dtype, choices, desc = self._parse_field_spec(spec)
                builder.field(
                    name,
                    dtype=dtype,
                    choices=choices,
                    description=desc,
                    cardinality=(
                        "required_one"
                        if record_mode and dtype == "str"
                        else "zero_or_more"
                        if record_mode
                        else None
                    ),
                    exclusive=record_mode is not None,
                )
        return schema

    def extract_relations(
        self,
        text: str,
        relation_types,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract relations."""
        schema = self.create_schema().relations(relation_types)
        return self.extract(
            text,
            schema,
            threshold,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def batch_extract_relations(
        self,
        texts: List[str],
        relation_types,
        batch_size: int = 8,
        threshold: float = 0.5,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        max_len: Optional[int] = None,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract relations."""
        schema = self.create_schema().relations(relation_types)
        return self.batch_extract(
            texts,
            schema,
            batch_size,
            threshold,
            0,
            format_results,
            include_confidence,
            include_spans,
            max_len=max_len,
            overlap_policy=overlap_policy,
        )

    def extract_relations_long(
        self,
        text: str,
        relation_types,
        threshold: float = 0.5,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        batch_size: int = 8,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        overlap_policy: Optional[str] = None,
    ) -> Dict:
        """Extract relations from a long document."""
        return self.extract_long(
            text,
            self.create_schema().relations(relation_types),
            threshold=threshold,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            overlap_policy=overlap_policy,
        )

    def batch_extract_relations_long(
        self,
        texts: List[str],
        relation_types,
        batch_size: int = 8,
        threshold: float = 0.5,
        num_workers: int = 0,
        format_results: bool = True,
        include_confidence: bool = False,
        include_spans: bool = False,
        chunk_size: int = 384,
        chunk_overlap: int = 64,
        overlap_policy: Optional[str] = None,
    ) -> List[Dict]:
        """Batch extract relations from long documents."""
        return self.batch_extract_long(
            texts,
            self.create_schema().relations(relation_types),
            batch_size=batch_size,
            threshold=threshold,
            num_workers=num_workers,
            format_results=format_results,
            include_confidence=include_confidence,
            include_spans=include_spans,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overlap_policy=overlap_policy,
        )

    def _parse_field_spec(
        self, spec: Union[str, Dict]
    ) -> Tuple[str, str, Optional[List[str]], Optional[str]]:
        """Parse field specification string or dictionary."""
        if isinstance(spec, dict):
            return (
                spec.get("name", ""),
                spec.get("dtype", "list"),
                spec.get("choices"),
                spec.get("description"),
            )

        parts = spec.split("::")
        name = parts[0]
        dtype, choices, desc = "list", None, None
        dtype_explicitly_set = False

        if len(parts) == 1:
            return name, dtype, choices, desc

        for part in parts[1:]:
            if part in ["str", "list"]:
                dtype = part
                dtype_explicitly_set = True
            elif part.startswith("[") and part.endswith("]"):
                choices = [c.strip() for c in part[1:-1].split("|")]
                if not dtype_explicitly_set:
                    dtype = "str"
            else:
                desc = part

        return name, dtype, choices, desc
