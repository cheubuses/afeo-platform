from eo.airsat import inspection


def _run_validation(tmp_path, monkeypatch, *, bounds, projection_model):
    raster_path = tmp_path / "sample.tiff"
    metadata_path = tmp_path / "sample.xml"
    raster_path.touch()
    metadata_path.touch()

    raster = {
        "driver": "GTiff",
        "width": 20480,
        "height": 24000,
        "band_count": 1,
        "crs": "EPSG:4326",
        "bounds": bounds,
        "resolution": [4.465567e-06, 4.489220e-06],
        "transform": [
            4.465567e-06, 0.0, 36.8930566488,
            0.0, -4.489220e-06, -1.2661303984,
        ],
        "data_types": ["uint16"],
        "nodata": None,
        "block_shapes": [[256, 256]],
        "is_tiled": True,
        "compression": "LZW",
    }

    metadata = {
        "width": "20480",
        "height": "24000",
        "projection_model": projection_model,
        "footprint_extent": {
            "west": 36.892746,
            "south": -1.373979,
            "east": 36.984885,
            "north": -1.266055,
        },
    }

    monkeypatch.setattr(
        inspection, "_inspect_raster", lambda path: raster
    )
    monkeypatch.setattr(
        inspection, "_inspect_xml", lambda path: metadata
    )

    return inspection.validate_airsat05(raster_path, metadata_path)


def test_bounds_check_reports_axis_aligned_difference(
    tmp_path, monkeypatch
):
    result = _run_validation(
        tmp_path,
        monkeypatch,
        bounds={
            "west": 36.89305664883051,
            "south": -1.3738716687050883,
            "east": 36.98451146483555,
            "north": -1.2661303983690733,
        },
        projection_model=None,
    )

    validation = result["validation"]
    check = next(
        item for item in validation["checks"]
        if item["name"] == "tiff_bounds_match_xml_footprint"
    )

    assert result["status"] == "warning"
    assert validation["error_count"] == 0
    assert check["passed"] is False
    assert check["comparison_type"] == "axis_aligned_bounds"
    assert check["tolerance_m"] == 1.0
    assert check["maximum_edge_difference_m"] == 41.571
    assert check["edge_differences_m"] == {
        "west_m": 34.572,
        "east_m": -41.571,
        "south_m": 11.868,
        "north_m": -8.337,
    }


def test_utm_xml_and_geographic_tiff_are_reported_as_unresolved(
    tmp_path, monkeypatch
):
    result = _run_validation(
        tmp_path,
        monkeypatch,
        bounds={
            "west": 36.892746,
            "south": -1.373979,
            "east": 36.984885,
            "north": -1.266055,
        },
        projection_model="UTM",
    )

    validation = result["validation"]
    check = next(
        item for item in validation["checks"]
        if item["name"] == "projection_model_consistency"
    )

    assert result["status"] == "warning"
    assert validation["error_count"] == 0
    assert check["passed"] is False
    assert check["status"] == "unresolved"
    assert check["xml_projection_model"] == "UTM"
    assert check["tiff_crs"] == "EPSG:4326"
    assert "not proof" in check["note"]
    assert any(
        "unresolved metadata discrepancy" in warning
        for warning in validation["warnings"]
    )


def test_projection_check_runs_when_xml_footprint_is_missing(
    tmp_path, monkeypatch
):
    result = _run_validation(
        tmp_path,
        monkeypatch,
        bounds={
            "west": 36.89305664883051,
            "south": -1.3738716687050883,
            "east": 36.98451146483555,
            "north": -1.2661303983690733,
        },
        projection_model="UTM",
    )

    # Simulate XML metadata with no usable footprint.
    metadata = {
        "width": "20480",
        "height": "24000",
        "projection_model": "UTM",
        "footprint_extent": None,
    }
    monkeypatch.setattr(
        inspection, "_inspect_xml", lambda path: metadata
    )

    result = inspection.validate_airsat05(
        tmp_path / "sample.tiff",
        tmp_path / "sample.xml",
    )

    validation = result["validation"]
    projection_check = next(
        item for item in validation["checks"]
        if item["name"] == "projection_model_consistency"
    )

    assert result["status"] == "failed"
    assert projection_check["status"] == "unresolved"
    assert projection_check["passed"] is False
    assert any(
        "unresolved metadata discrepancy" in warning
        for warning in validation["warnings"]
    )
    assert projection_check["passed"] is False
    assert any(
        "unresolved metadata discrepancy" in warning
        for warning in validation["warnings"]
    )
