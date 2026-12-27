"""Numbers of the labels: given, or taken from the QuPath classes of the file."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import warnings

import numpy as np
from wholeslidedata.annotation.labels import Labels
from wholeslidedata.data.files import WholeSlideAnnotationFile
from wholeslidedata.data.mode import WholeSlideMode
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser as OriginalParser

from test_wholeslideimage import SyntheticBackend
from wsi_data.wholeslidedata import utils
from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile
from wsi_data.wholeslidedata.parser import QuPathAnnotationParser
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

NAMES = ("tumor", "Stroma", "healthy", "Tumor", None)
FILES = {"mrwsi": MultiResWholeSlideImageFile, "wsi": MyWholeSlideImageFile}


def outline(number, name) -> dict:
    """A square of 100 pixels; square number n starts at x = 200 n."""
    x = 200 * number
    corners = [[x, 100], [x + 100, 100], [x + 100, 200], [x, 200], [x, 100]]
    properties = {} if name is None else {"classification": {"name": name}}
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [corners]}, "properties": properties}


def numbers(annotations) -> list:
    return [(annotation.label.name, annotation.label.value) for annotation in annotations]


class TestLabelNumbers(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.path = Path(tmpdir.name) / "s1.geojson"
        self.write(*NAMES)

    def write(self, *names) -> None:
        self.path.write_text(json.dumps([outline(number, name) for number, name in enumerate(names)]))

    def slide(self, labels=None, cls=MultiResWholeSlideImage):
        return cls(self.path.with_suffix(".tif"), SyntheticBackend, annotation_path=str(self.path), labels=labels)

    def test_a_slide_uses_the_given_labels(self) -> None:
        for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
            for labels, expected in (
                ({"tumor": 7}, [("tumor", 7)] * 2),
                ({"TUMOR": 7, "stroma": 3}, [("tumor", 7), ("stroma", 3), ("tumor", 7)]),
                (["stroma", "tumor"], [("tumor", 2), ("stroma", 1), ("tumor", 2)]),
            ):
                with self.subTest(cls.__name__, labels=labels):
                    slide = self.slide(labels, cls)
                    self.assertEqual(numbers(slide.annotation.annotations), expected)
                    _, mask = slide.get_data(50, 150, 40, 40, 0.25, with_mask=True)
                    mask = mask["target"] if cls is MultiResWholeSlideImage else mask
                    np.testing.assert_array_equal(mask, np.full((40, 40), dict(expected)["tumor"]))

    def test_classes_of_the_file_in_alphabetical_order(self) -> None:
        expected = [("tumor", 3), ("stroma", 2), ("healthy", 1), ("tumor", 3)]
        self.assertEqual(numbers(self.slide().annotation.annotations), expected)
        code = (
            "import json, sys; from wsi_data.wholeslidedata.parser import QuPathAnnotationParser as Parser; "
            "print(json.dumps([(a.label.name, a.label.value) for a in Parser().parse(sys.argv[1])]))"
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        runs = [
            subprocess.Popen([sys.executable, "-B", "-c", code, str(self.path)],
                             env={**env, "PYTHONHASHSEED": seed}, stdout=subprocess.PIPE, text=True)
            for seed in ("1", "2", "3")
        ]
        for run in runs:
            output, _ = run.communicate()
            self.assertEqual(run.returncode, 0)
            self.assertEqual([tuple(pair) for pair in json.loads(output)], expected)

    def test_a_file_without_classes(self) -> None:
        self.write(None, None)
        self.assertEqual(numbers(self.slide().annotation.annotations), [("annotation", 1)] * 2)

    def test_nothing_found_is_a_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, r"s1\.geojson has no annotations with the labels \['other'\]"):
            self.slide({"other": 1})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # wholeslidedata warns about an empty file
            for text in ("[]", ""):
                self.path.write_text(text)
                with self.subTest(text), self.assertRaisesRegex(ValueError, r"s1\.geojson has no annotations$"):
                    self.slide()

    def test_a_slide_without_an_annotation_file(self) -> None:
        for labels in (None, {"tumor": 7}):
            slide = MultiResWholeSlideImage(self.path.with_suffix(".tif"), SyntheticBackend, labels=labels)
            self.assertIsNone(slide.annotation)
            self.assertEqual(slide.get_data(50, 150, 40, 40, 0.25)["target"].shape, (40, 40, 3))

    def test_batch_sampler(self) -> None:
        self.write("tissue", "tumor")
        own = QuPathAnnotationParser(labels={"tissue": 8, "tumor": 9})
        for file_type, cls in FILES.items():
            for parser, labels, expected in (
                (None, {"tumor": 5, "tissue": 3}, [3, 5]),
                (OriginalParser, {"tumor": 5, "tissue": 3}, [3, 5]),
                (QuPathAnnotationParser, {"tumor": 5, "tissue": 3}, [3, 5]),
                (None, None, [1, 2]),
                (QuPathAnnotationParser, None, [1, 2]),
                (own, {"tumor": 5, "tissue": 3}, [8, 9]),
                (own, None, [8, 9]),
            ):
                with self.subTest(file_type, parser=parser, labels=labels):
                    batches, references, _ = utils.create_batch_sampler(
                        image_files=[cls("default", self.path.with_suffix(".tif"), image_backend=SyntheticBackend)],
                        annotation_files=[WholeSlideAnnotationFile("default", self.path, annotation_parser=parser)],
                        file_type=file_type,
                        tile_size=40,
                        labels=labels,
                        spacing={"target": 0.25} if file_type == "mrwsi" else 0.25,
                    )
                    found = []
                    while chosen := references.batch():
                        _, (sample,) = batches.batch(chosen)
                        found += [np.unique(mask).tolist() for sizes in sample.values() for mask in sizes.values()]
                    self.assertEqual(found, [[number] for number in expected])

    def test_batch_sampler_with_folders(self) -> None:
        self.write("tissue", "tumor")
        self.path.with_suffix(".tif").touch()
        folder, find = self.path.parent, utils.whole_slide_files_from_folder_factory

        def find_synthetic(*args, **settings):
            if "image_backend" in settings:
                settings["image_backend"] = SyntheticBackend
            return find(*args, **settings)

        for file_type in FILES:
            for labels, expected in (
                (None, [1, 2]), ({"tumor": 5, "tissue": 3}, [3, 5]), ({"tissue": 0, "tumor": 1}, [0, 1]),
            ):
                with (
                    self.subTest(file_type, labels=labels),
                    mock.patch.object(utils, "whole_slide_files_from_folder_factory", find_synthetic),
                ):
                    batches, references, _ = utils.create_batch_sampler(
                        folder, folder, slide_extension=".tif", file_type=file_type, tile_size=40, labels=labels,
                        spacing={"target": 0.25} if file_type == "mrwsi" else 0.25,
                    )
                    found = set()
                    while chosen := references.batch():
                        _, samples = batches.batch(chosen)
                        found |= {
                            number for sample in samples for sizes in sample.values()
                            for mask in sizes.values() for number in np.unique(mask).tolist()
                        }
                    self.assertEqual(sorted(found), expected)

    def test_batch_sampler_with_paths(self) -> None:
        """Paths are read like the files of a folder, whatever their names, and can be mixed with file objects."""
        paths = [self.path.with_name(f"{name}.geojson") for name in ("mask_tif", "b")]
        self.write("tissue", "tumor")
        for path in paths:
            path.write_text(self.path.read_text())

        def make(cls):
            return lambda mode, path, image_backend: cls(mode, path, image_backend=SyntheticBackend)

        def count(references) -> int:
            return sum(len(batch) for batch in iter(references.batch, []))

        for file_type, cls in FILES.items():
            slides = [path.with_suffix(".tif") for path in paths]
            spacing = {"target": 0.25} if file_type == "mrwsi" else 0.25
            settings = dict(file_type=file_type, tile_size=20, spacing=spacing)
            with mock.patch.dict(utils.FILE_TYPES, {file_type: make(cls)}):
                for given in (paths, [str(path) for path in paths]):
                    batches, references, _ = utils.create_batch_sampler(
                        image_files=[slides[0], str(slides[1])], annotation_files=given, **settings
                    )
                    one, _, _ = utils.create_batch_sampler(
                        image_files=slides[:1], annotation_files=paths[:1], **settings
                    )
                    self.assertEqual((len(batches.dataset), len(one.dataset)), (2, 1))
                    self.assertGreater(len(references), 4)  # tiles, not one for each of the 4 outlines
                    found = set()
                    while chosen := references.batch():
                        _, (sample,) = batches.batch(chosen)
                        for sizes in sample.values():
                            found.update(*(np.unique(mask).tolist() for mask in sizes.values()))
                    self.assertEqual(found, {1, 2})

                own = QuPathAnnotationParser(labels={"tissue": 8, "tumor": 9})  # without tiles
                _, references, _ = utils.create_batch_sampler(
                    image_files=[cls("default", slides[0], image_backend=SyntheticBackend), slides[1]],
                    annotation_files=[WholeSlideAnnotationFile("default", paths[0], annotation_parser=own), paths[1]],
                    **settings,
                )
                mixed = count(references)
                _, references, _ = utils.create_batch_sampler(
                    image_files=slides[1:], annotation_files=paths[1:], **settings
                )
                self.assertEqual(mixed, 2 + count(references))

    def test_paths_and_folders_give_the_same_tiles_and_masks(self) -> None:
        self.write("tissue", "tumor", "tissue")
        self.path.with_suffix(".tif").touch()
        folder, find = self.path.parent, utils.whole_slide_files_from_folder_factory

        def find_synthetic(*args, **settings):
            if "image_backend" in settings:
                settings["image_backend"] = SyntheticBackend
            return find(*args, **settings)

        def make(mode, path, image_backend):
            return MultiResWholeSlideImageFile(mode, path, image_backend=SyntheticBackend)

        settings = dict(
            tile_size=20, spacing={"target": 0.5}, ratio=2, stride_overlap_percentage=0.5, intersection_percentage=0.4
        )
        results = []
        with (
            mock.patch.object(utils, "whole_slide_files_from_folder_factory", find_synthetic),
            mock.patch.dict(utils.FILE_TYPES, {"mrwsi": make}),
        ):
            given = {"image_files": [self.path.with_suffix(".tif")], "annotation_files": [self.path]}
            batches, references, _ = utils.create_batch_sampler(**given, **settings)
        with mock.patch.object(utils, "whole_slide_files_from_folder_factory", find_synthetic):
            of_folder = utils.create_batch_sampler(folder, folder, slide_extension=".tif", **settings)
        for sampler, chosen in ((batches, references), of_folder[:2]):
            items = [item for batch in iter(chosen.batch, []) for item in batch]
            read = [sampler.batch([item]) for item in items]
            results.append(([str(item) for item in items], [
                array for arrays in read for part in arrays for sizes in part[0].values() for array in sizes.values()
            ]))
        (points, arrays), (expected_points, expected_arrays) = results
        self.assertGreater(len(points), 3)
        self.assertEqual(points, expected_points)
        self.assertEqual(len(arrays), len(expected_arrays))
        for array, expected in zip(arrays, expected_arrays):
            np.testing.assert_array_equal(array, expected)

    def test_labels_in_every_form_are_cut_into_tiles(self) -> None:
        self.write("tissue", "Tumor")
        labels = {"tissue": 1, "Tumor": 2}
        found = []
        for given in (labels, list(labels), Labels.create(labels)):
            (file,) = utils.get_files(annotations_dir=self.path.parent, labels=given, tile_size=20)[1]
            found.append([(*numbers([tile]), tuple(tile.bounds)) for tile in file.open().annotations])
        self.assertGreater(len(found[0]), 4)
        self.assertEqual(found[1:], [found[0]] * 2)

    def test_labels_in_every_form_give_the_same_batches(self) -> None:
        self.write("tissue", "Tumor")
        labels = {"tissue": 1, "Tumor": 2}

        def make(mode, path, image_backend):
            return MultiResWholeSlideImageFile(mode, path, image_backend=SyntheticBackend)

        found = []
        for given in (labels, list(labels), Labels.create(labels)):
            with mock.patch.dict(utils.FILE_TYPES, {"mrwsi": make}):
                batches, references, _ = utils.create_batch_sampler(
                    image_files=[self.path.with_suffix(".tif")],
                    annotation_files=[self.path],
                    labels=given,
                    tile_size=20,
                    spacing={"target": 0.25},
                )
            masks = []
            for chosen in iter(references.batch, []):
                _, (sample,) = batches.batch(chosen)
                masks += [mask for sizes in sample.values() for mask in sizes.values()]
            found.append(np.stack(masks))
        self.assertGreater(len(found[0]), 4)
        self.assertEqual(np.unique(found[0]).tolist(), [1, 2])
        for masks in found[1:]:
            np.testing.assert_array_equal(masks, found[0])

    def test_file_objects_keep_their_mode_and_parser(self) -> None:
        """A path gets the mode of the object with its name; `labels` are not checked if there are only objects."""
        self.write("tissue")
        slide = self.path.with_suffix(".tif")
        own = QuPathAnnotationParser(labels={"tissue": 1})

        def make(mode, path, image_backend):
            return MultiResWholeSlideImageFile(mode, path, image_backend=SyntheticBackend)

        for mode in ("default", "training", WholeSlideMode.default):
            slide_object = make(mode, slide, None)
            annotation_object = WholeSlideAnnotationFile(mode, self.path, annotation_parser=own)
            for slides, annotations, labels in (
                (slide_object, annotation_object, {"tissue": np.int64(1)}),
                (slide_object, self.path, {"tissue": 1}),
                (slide, annotation_object, {"tissue": 1}),
            ):
                with self.subTest(mode=mode, slides=slides, annotations=annotations), mock.patch.dict(
                    utils.FILE_TYPES, {"mrwsi": make}
                ):
                    _, references, _ = utils.create_batch_sampler(
                        image_files=[slides], annotation_files=[annotations], labels=labels, tile_size=20
                    )
                    self.assertGreater(len(references.batch()), 0)

    def test_one_spacing_can_be_a_whole_number(self) -> None:
        self.write("tissue", "tumor")

        def make(cls):
            return lambda mode, path, image_backend: cls(mode, path, image_backend=SyntheticBackend)

        def read(file_type, spacing):
            with mock.patch.dict(utils.FILE_TYPES, {file_type: make(FILES[file_type])}):
                batches, references, _ = utils.create_batch_sampler(
                    image_files=[self.path.with_suffix(".tif")],
                    annotation_files=[self.path],
                    file_type=file_type,
                    tile_size=20,
                    ratio=4,
                    spacing=spacing,
                )
            images, masks = batches.batch(references.batch())
            return [array for part in (images, masks) for sizes in part[0].values() for array in sizes.values()]

        for file_type, whole, decimal in (("wsi", 1, 1.0), ("mrwsi", {"target": 1}, {"target": 1.0})):
            with self.subTest(file_type):
                found, expected = read(file_type, whole), read(file_type, decimal)
                self.assertEqual(len(found), 2)
                for array, other in zip(found, expected):
                    np.testing.assert_array_equal(array, other)
        for spacing in (True, "1", {"target": 1}):
            with self.subTest(spacing=spacing), self.assertRaisesRegex(AssertionError, "one spacing"):
                read("wsi", spacing)

    def test_other_annotation_files_are_refused_at_once(self) -> None:
        folder = self.path.parent
        for name in (".xml", ".json", ".GEOJSON"):
            for read in (
                lambda: utils.get_files(annotations_dir=folder, ann_extension=name),
                lambda: utils.create_batch_sampler(folder, folder, ann_extension=name),
                lambda: utils.create_batch_sampler(image_files=["a.tif"], annotation_files=[folder / f"a{name}"]),
            ):
                with self.subTest(name), self.assertRaisesRegex(ValueError, r"end in '\.geojson'.*" + name):
                    read()

    def test_nothing_usable_in_a_folder_is_a_clear_error(self) -> None:
        folder = self.path.parent
        self.write("tissue")
        parser = QuPathAnnotationParser(labels={"other": 1})
        self.assertEqual(parser.parse(self.path), [])
        nothing = r"s1\.geojson has no annotations with the labels \['other'\]$"
        too_small = r"s1\.geojson has annotations with the labels \['tissue'\], but none has room for a tile$"

        def make(mode, path, image_backend):
            return MultiResWholeSlideImageFile(mode, path, image_backend=SyntheticBackend)

        for labels, tile_size, message in (({"other": 1}, 20, nothing), ({"tissue": 1}, 5000, too_small)):
            settings = dict(labels=labels, tile_size=tile_size)
            (file,) = utils.get_files(annotations_dir=folder, **settings)[1]
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    file.open()
                with mock.patch.dict(utils.FILE_TYPES, {"mrwsi": make}), self.assertRaisesRegex(ValueError, message):
                    utils.create_batch_sampler(
                        image_files=[self.path.with_suffix(".tif")], annotation_files=[self.path], **settings
                    )
        _, _, (raw,) = utils.get_files(
            annotations_dir=folder, return_raw_annotation=True, segmentation_labels={"other": 1}
        )
        with self.assertRaisesRegex(ValueError, nothing):
            raw.open()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.path.write_text("")
            (file,) = utils.get_files(annotations_dir=folder)[1]
            with self.assertRaisesRegex(ValueError, r"has no annotations with the labels \['tissue'\]$"):
                file.open()

    def test_an_annotation_path_can_be_a_path_or_text(self) -> None:
        self.write("tumor")
        for path in (self.path, str(self.path)):
            slide = MultiResWholeSlideImage(self.path.with_suffix(".tif"), SyntheticBackend, annotation_path=path)
            self.assertEqual(numbers(slide.annotation.annotations), [("tumor", 1)])
        with self.assertRaisesRegex(AssertionError, "geojson"):
            MultiResWholeSlideImage(self.path.with_suffix(".tif"), SyntheticBackend, annotation_path=Path("a.xml"))

    def test_slide_files_use_openslide_by_default(self) -> None:
        for file_type, cls in FILES.items():
            for settings in ({}, {"image_backend": None}, {"image_backend": "openslide"}):
                with self.subTest(file_type, settings=settings), mock.patch(
                    f"wsi_data.wholeslidedata.files.{cls.__name__.removesuffix('File')}"
                ) as opened:
                    cls("default", self.path.with_suffix(".tif"), **settings).open()
                    self.assertEqual(opened.call_args.args[1], "openslide")


if __name__ == "__main__":
    unittest.main()
