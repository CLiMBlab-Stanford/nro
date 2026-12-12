"""Bounded raw-image staging, conversion, and metadata sanitization."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np

from nro.engine.io import atomic_output_path, atomic_write_text

from .config import ALLOWED_TYPES, identifier
from .errors import BidsificationError
from .metadata import PUBLIC_FIELDS, enrich_metadata, policy_identity
from .paths import secure_directory

METADATA_FIELDS = {
    "RepetitionTime",
    "EchoTime",
    "EchoNumber",
    "EchoNumbers",
    "ComplexImageComponent",
    "FlipAngle",
    "MagneticFieldStrength",
    "NonlinearGradientCorrection",
    "PhaseEncodingDirection",
    "TotalReadoutTime",
    "EffectiveEchoSpacing",
    "SliceTiming",
    "MultibandAccelerationFactor",
    "ParallelReductionFactorInPlane",
    "ReconMatrixPE",
    "AcquisitionMatrixPE",
    "BandwidthPerPixelPhaseEncode",
    "InPlanePhaseEncodingDirectionDICOM",
    "ImageOrientationPatientDICOM",
    "PartialFourier",
    "SliceThickness",
    "SpacingBetweenSlices",
    "DwellTime",
    "InversionTime",
    "NumberOfVolumesDiscardedByScanner",
    "NumberOfVolumesDiscardedByUser",
    "AcquisitionTime",
    "SeriesNumber",
    "ImageType",
    "Manufacturer",
    "ManufacturersModelName",
    "ReceiveCoilName",
    "MRAcquisitionType",
} | PUBLIC_FIELDS


def command(argv: list[str], *, env: dict | None = None) -> None:
    """Run a converter without persisting potentially identifying tool output."""
    try:
        subprocess.run(
            argv, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
        )
    except (OSError, subprocess.CalledProcessError):
        raise BidsificationError(
            f"{Path(argv[0]).name} failed; no output has been approved for publication"
        ) from None


def temporary_raw(record: dict) -> Path:
    """Resolve deterministic node-local raw staging without creating it."""
    return (
        Path("/tmp/nro/bidsify")
        / identifier(record["server"])
        / identifier(record["remote_session"])
        / identifier(record["id"])
    )


def _bids_guess(metadata: dict) -> tuple[str, str] | None:
    """Normalize dcm2niix's metadata-derived BIDS type suggestion."""
    value = metadata.get("BidsGuess")
    if (
        not isinstance(value, list)
        or len(value) < 2
        or not all(isinstance(part, str) for part in value[:2])
    ):
        return None
    datatype, name = value[:2]
    suffix = name.rsplit("_", 1)[-1].split(".", 1)[0]
    return datatype, suffix


def classify(metadata: dict, rules: list[dict]) -> dict:
    """Classify converted data from `BidsGuess`, then apply configured refinements."""
    guess = _bids_guess(metadata)
    evidence = list(guess) if guess is not None else None
    if guess is None:
        return {
            "datatype": "ignore",
            "suffix": "ignore",
            "confirmed": False,
            "classification": {
                "bids_guess": evidence,
                "source": "unmatched",
                "reason": "dcm2niix did not provide a usable BidsGuess",
            },
        }
    if guess[0].lower() in {"derived", "discard"}:
        return {
            "datatype": "ignore",
            "suffix": "ignore",
            "confirmed": False,
            "classification": {
                "bids_guess": evidence,
                "source": "dcm2niix",
                "reason": f"dcm2niix classified the acquisition as {guess[0]}",
            },
        }
    if guess not in ALLOWED_TYPES:
        return {
            "datatype": "ignore",
            "suffix": "ignore",
            "confirmed": False,
            "classification": {
                "bids_guess": evidence,
                "source": "unsupported",
                "reason": "the BidsGuess type is outside nro's supported raw inputs",
            },
        }
    kind = guess
    text = "\n".join(
        str(metadata.get(field, ""))
        for field in ("SeriesDescription", "ProtocolName", "SequenceName")
    )
    for rule in rules:
        if re.search(rule["pattern"], text):
            kind = rule["datatype"], rule["suffix"]
            source = "protocol_rule"
            break
    else:
        source = "dcm2niix"
    return {
        "datatype": kind[0],
        "suffix": kind[1],
        "confirmed": True,
        "classification": {
            "bids_guess": evidence,
            "source": source,
            "reason": "accepted metadata-derived image type",
        },
    }


_PART_LABELS = {
    "M": "mag",
    "MAG": "mag",
    "MAGNITUDE": "mag",
    "P": "phase",
    "PH": "phase",
    "PHASE": "phase",
    "R": "real",
    "REAL": "real",
    "I": "imag",
    "IMAG": "imag",
    "IMAGINARY": "imag",
}


def _positive_integer(value: object, field: str) -> str | None:
    """Return a positive-integer entity value, or reject invalid metadata."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise BidsificationError(f"{field} must be a positive integer")
    if isinstance(value, int) or isinstance(value, str) and value.isdigit():
        number = int(value)
        if number > 0:
            return str(number)
    raise BidsificationError(f"{field} must be a positive integer")


def _echo_number(metadata: dict) -> str | None:
    """Read the singular or plural converter spelling of the echo number."""
    values = {
        value
        for field in ("EchoNumber", "EchoNumbers")
        if (value := _positive_integer(metadata.get(field), field)) is not None
    }
    if len(values) > 1:
        raise BidsificationError("EchoNumber and EchoNumbers disagree")
    return next(iter(values), None)


def _echo_time(value: object) -> float | None:
    """Return a positive echo time suitable for ordering, when present."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise BidsificationError("EchoTime must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise BidsificationError("EchoTime must be a positive number") from None
    if not np.isfinite(number) or number <= 0:
        raise BidsificationError("EchoTime must be a positive number")
    return number


def _metadata_part(metadata: dict) -> str | None:
    """Return the BIDS part label established by complex-image metadata."""
    labels = set()
    component = metadata.get("ComplexImageComponent")
    if isinstance(component, str) and component.upper() in _PART_LABELS:
        labels.add(_PART_LABELS[component.upper()])
    image_type = metadata.get("ImageType", [])
    if isinstance(image_type, str):
        image_type = re.split(r"[\\\\, ]+", image_type)
    if isinstance(image_type, list):
        labels.update(
            _PART_LABELS[token.upper()]
            for token in image_type
            if isinstance(token, str) and token.upper() in _PART_LABELS
        )
    if len(labels) > 1:
        raise BidsificationError("Converted metadata contain conflicting complex-image components")
    return next(iter(labels), None)


def _guess_entities(metadata: dict) -> dict[str, str]:
    """Read BIDS entities that dcm2niix included in its type suggestion."""
    guess = metadata.get("BidsGuess")
    if not isinstance(guess, list) or len(guess) < 2 or not isinstance(guess[1], str):
        return {}
    entities = {
        key: value
        for key, value in re.findall(r"(?:^|_)(echo|part)-([A-Za-z0-9]+)(?=_|$)", guess[1])
    }
    if "echo" in entities:
        entities["echo"] = _positive_integer(entities["echo"], "BidsGuess echo")
    if "part" in entities and entities["part"] not in {"mag", "phase", "real", "imag"}:
        raise BidsificationError("BidsGuess contains an unsupported part entity")
    return entities


def _output_entities(metadata: list[dict]) -> list[dict[str, str]]:
    """Derive output-level BIDS entities only when converter metadata establishes them."""
    entities = [_guess_entities(item) for item in metadata]
    echoes = [_echo_number(item) for item in metadata]
    echo_times = [_echo_time(item.get("EchoTime")) for item in metadata]
    parts = [_metadata_part(item) for item in metadata]
    distinct_echo_times = sorted({value for value in echo_times if value is not None})
    if len(distinct_echo_times) > 1:
        if any(value is None for value in echo_times):
            raise BidsificationError(
                "Only some converted images provide the EchoTime needed for echo ordering"
            )
        ranks = [str(distinct_echo_times.index(value) + 1) for value in echo_times]
        for number, rank in zip(echoes, ranks):
            if number is not None and number != rank:
                raise BidsificationError("Echo number and EchoTime ordering disagree")
        echoes = ranks
    for key, values in (("echo", echoes), ("part", parts)):
        distinct = {value for value in values if value is not None}
        if len(distinct) > 1:
            if any(value is None for value in values):
                raise BidsificationError(
                    f"Only some converted images provide the metadata needed for the {key} entity"
                )
            for output, value in zip(entities, values):
                previous = output.get(key)
                if previous is not None and previous != value:
                    raise BidsificationError(
                        f"BidsGuess and converted metadata disagree about the {key} entity"
                    )
                output[key] = value
    return entities


def extract(source: Path, destination: Path) -> None:
    """Extract regular archive members under opaque names, excluding links and traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for index, member in enumerate(archive.infolist()):
                if member.is_dir():
                    continue
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise BidsificationError("Archive links are not accepted")
                with (
                    archive.open(member) as src,
                    (destination / f"{index:08d}.dcm").open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
    elif tarfile.is_tarfile(source):
        with tarfile.open(source) as archive:
            for index, member in enumerate(archive):
                if member.isdir():
                    continue
                if not member.isfile():
                    raise BidsificationError("Only regular archive members are accepted")
                with (
                    archive.extractfile(member) as src,
                    (destination / f"{index:08d}.dcm").open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(source, destination / "00000000.dcm")


def sanitize_image(source: Path, destination: Path) -> None:
    """Validate image values and write a NIfTI header without free-text extensions."""
    image = nib.load(source)
    data = np.asanyarray(image.dataobj)
    if data.ndim not in (3, 4) or not np.isfinite(data).all() or not np.any(data):
        raise BidsificationError(
            "Converted image is empty, nonfinite, or has unsupported dimensions"
        )
    header = image.header.copy()
    header.extensions.clear()
    for field in ("descrip", "aux_file", "intent_name", "db_name"):
        if field in header:
            header[field] = b""
    with atomic_output_path(destination) as temporary:
        nib.save(nib.Nifti1Image(data, image.affine, header), temporary)
        temporary.chmod(0o660)


def _restore_output(source: dict, prior: dict | None, saved: dict) -> dict:
    """Merge prepared output facts into the current review record."""
    item = deepcopy(prior if prior is not None else source)
    for field in (
        "id",
        "source_id",
        "output_key",
        "helper",
        "datatype",
        "suffix",
        "confirmed",
        "classification",
        "metadata",
        "metadata_warnings",
        "metadata_conflicts",
        "metadata_underivable",
    ):
        item[field] = deepcopy(saved[field])
    entities = dict(item.get("entities", {}))
    entities.update(saved["inferred_entities"])
    item["entities"] = entities
    if prior is None:
        item["entities_confirmed"] = False
    return item


def prepare_images(record: dict, items: list[dict], shared: Path, source) -> list[dict]:
    """Convert one source acquisition into one or more sanitized output records.

    Raw data is downloaded and converted entirely in /tmp. Anatomical images
    are stripped there. Every converted image retains its own classification,
    metadata, helper, and BIDS entities.
    """
    import pydicom

    if not items:
        raise ValueError("At least one source acquisition record is required")
    source_item = items[0]
    source_id = identifier(source_item.get("source_id", source_item["id"]))
    if any(identifier(item.get("source_id", item["id"])) != source_id for item in items):
        raise ValueError("Prepared outputs must belong to one source acquisition")
    output = shared / source_id
    marker = output / ".prepared.json"
    source_identity = {
        key: source_item[key] for key in ("acquisition", "file_token", "bytes", "source_revision")
    }
    overrides = {
        item.get("output_key", "*"): item["classification_override"]
        for item in items
        if item.get("classification_override")
    }
    checkpoint_base = {
        "source": source_identity,
        "overrides": overrides,
    }
    if marker.is_file():
        saved = json.loads(marker.read_text())
        from .publication import file_hash

        hashes = saved.get("hashes")
        saved_outputs = saved.get("outputs")
        if isinstance(saved_outputs, list):
            metadata_policy = {
                item["output_key"]: policy_identity(item.get("metadata", {}))
                for item in saved_outputs
            }
            checkpoint_identity = {
                **checkpoint_base,
                "metadata_policy": metadata_policy,
            }
            if (
                saved.get("identity") == checkpoint_identity
                and isinstance(hashes, dict)
                and all(
                    (output / name).is_file() and file_hash(output / name) == digest
                    for name, digest in hashes.items()
                )
                and all(
                    np.isfinite(np.asanyarray(nib.load(output / name).dataobj)).all()
                    for name in hashes
                    if name.endswith(".nii.gz")
                )
            ):
                prior = {item.get("output_key"): item for item in items}
                return [
                    _restore_output(source_item, prior.get(item["output_key"]), item)
                    for item in saved_outputs
                ]
        # Accept checkpoints written before one-to-many conversion support.
        checkpoint_identity = {
            "source": source_identity,
            "override": source_item.get("classification_override"),
            "metadata_policy": policy_identity(saved.get("metadata", {})),
        }
        if (
            saved.get("identity") == checkpoint_identity
            and isinstance(hashes, dict)
            and all(
                (output / name).is_file() and file_hash(output / name) == digest
                for name, digest in hashes.items()
            )
        ):
            image = output / "image.nii.gz"
            if not hashes or np.isfinite(np.asanyarray(nib.load(image).dataobj)).all():
                legacy = deepcopy(source_item)
                legacy.update(saved["classification"])
                legacy["source_id"] = source_id
                legacy["output_key"] = "converted.nii.gz"
                legacy["helper"] = source_id
                legacy["metadata"] = saved["metadata"]
                legacy["metadata_warnings"] = saved.get("metadata_warnings", [])
                legacy["metadata_conflicts"] = saved.get("metadata_conflicts", [])
                legacy["metadata_underivable"] = saved.get("metadata_underivable", {})
                return [legacy]
    root = temporary_raw(record) / source_id
    secure_directory(root)
    try:
        if shutil.disk_usage(root).free < max(source_item["bytes"] * 5, 100_000_000):
            raise BidsificationError("Insufficient node-local space for raw image conversion")
        raw = root / "source"
        if raw.is_symlink():
            raise BidsificationError("Unsafe raw download path")
        # An interrupted download is not trusted by size alone. Completed
        # sanitized helpers have a separate hash-checked checkpoint above.
        source.download(source_item, raw)
        dicoms, converted = root / "dicoms", root / "converted"
        for directory in (dicoms, converted):
            if directory.is_symlink():
                raise BidsificationError("Unsafe conversion directory")
            if directory.exists():
                shutil.rmtree(directory)
        extract(raw, dicoms)
        converted.mkdir(exist_ok=True)
        dicom_records = []
        for path in sorted(dicoms.iterdir()):
            header = pydicom.dcmread(path, stop_before_pixels=True)
            if getattr(header, "Modality", "") != "MR":
                raise BidsificationError("Only MR DICOM acquisitions are supported")
            dicom_records.append((header, path))
        config = record["config"]
        converter = [value.replace("{staging}", str(root)) for value in config["dcm2niix"]]
        stripper = [value.replace("{staging}", str(root)) for value in config["synthstrip"]]
        command(
            [
                *converter,
                "-b",
                "y",
                "-ba",
                "y",
                "-z",
                "y",
                "-f",
                "converted",
                "-o",
                str(converted),
                str(dicoms),
            ],
            env={**os.environ, "TMPDIR": str(root)},
        )
        images = sorted(converted.glob("*.nii.gz"))
        if not images:
            raise BidsificationError("Acquisition produced no NIfTI images")
        converted_outputs = []
        for original in images:
            sidecar = original.with_name(original.name[:-7] + ".json")
            if not sidecar.is_file():
                raise BidsificationError("A converted NIfTI image has no JSON sidecar")
            try:
                metadata = json.loads(sidecar.read_text())
            except (OSError, json.JSONDecodeError):
                raise BidsificationError(
                    "A converted NIfTI image has an invalid JSON sidecar"
                ) from None
            enrichment = enrich_metadata(metadata, dicom_records)
            converted_outputs.append((original, enrichment))
        inferred = _output_entities([item.metadata for _, item in converted_outputs])
        prior = {item.get("output_key"): item for item in items}
        multiple = len(converted_outputs) > 1
        if output.is_symlink():
            raise BidsificationError("Unsafe helper output path")
        if output.exists():
            shutil.rmtree(output)
        secure_directory(output)
        descriptors = []
        for index, ((original, enrichment), inferred_entities) in enumerate(
            zip(converted_outputs, inferred)
        ):
            output_key = original.name
            digest = hashlib.sha256(output_key.encode()).hexdigest()[:12]
            child_id = f"{source_id}-output-{digest}" if multiple else source_id
            helper = f"{source_id}/output-{digest}" if multiple else source_id
            previous = prior.get(output_key)
            override = previous.get("classification_override") if previous else None
            classification = (
                {
                    "datatype": override[0],
                    "suffix": override[1],
                    "confirmed": True,
                    "classification": {
                        "bids_guess": list(_bids_guess(enrichment.metadata) or ()),
                        "source": "review",
                        "reason": "operator-supplied classification",
                    },
                }
                if override
                else classify(enrichment.metadata, record["config"]["protocols"])
            )
            sanitized = {
                key: value for key, value in enrichment.metadata.items() if key in METADATA_FIELDS
            }
            helper_path = shared / helper
            secure_directory(helper_path)
            if classification["datatype"] != "ignore":
                prepared_image = original
                if classification["datatype"] == "anat":
                    stripped = root / f"stripped-{index}.nii.gz"
                    command(
                        [*stripper, "-i", str(original), "-o", str(stripped)],
                        env={**os.environ, "TMPDIR": str(root)},
                    )
                    checked = root / f"checked-{index}.nii.gz"
                    sanitize_image(stripped, checked)
                    prepared_image = checked
                sanitize_image(prepared_image, helper_path / "image.nii.gz")
                atomic_write_text(
                    helper_path / "image.json",
                    json.dumps(sanitized, indent=2),
                    mode=0o660,
                )
                geometry = nib.load(helper_path / "image.nii.gz")
                sanitized["_shape"] = list(geometry.shape)
                sanitized["_affine"] = geometry.affine.tolist()
            descriptor = {
                "id": child_id,
                "source_id": source_id,
                "output_key": output_key,
                "helper": helper,
                **classification,
                "inferred_entities": inferred_entities,
                "metadata": sanitized,
                "metadata_warnings": list(enrichment.warnings),
                "metadata_conflicts": list(enrichment.conflicts),
                "metadata_underivable": dict(enrichment.underivable),
                "metadata_derivations": enrichment.derivations,
                "hardware_profile": enrichment.hardware_profile,
            }
            descriptors.append(descriptor)
        from .publication import file_hash

        hashes = {
            str(path.relative_to(output)): file_hash(path)
            for path in output.rglob("*")
            if path.is_file() and path != marker
        }

        atomic_write_text(
            marker,
            json.dumps(
                {
                    "identity": {
                        **checkpoint_base,
                        "metadata_policy": {
                            item["output_key"]: policy_identity(item["metadata"])
                            for item in descriptors
                        },
                    },
                    "hashes": hashes,
                    "outputs": descriptors,
                }
            ),
            mode=0o660,
            durable=True,
        )
        return [
            _restore_output(source_item, prior.get(item["output_key"]), item)
            for item in descriptors
        ]
    finally:
        if root.exists():
            shutil.rmtree(root)


def prepare_image(record: dict, item: dict, shared: Path, source) -> dict:
    """Prepare a source that is expected to contain one converted image."""
    prepared = prepare_images(record, [item], shared, source)
    if len(prepared) != 1:
        raise BidsificationError("Use prepare_images for a source with multiple outputs")
    item.clear()
    item.update(prepared[0])
    return item["metadata"]
