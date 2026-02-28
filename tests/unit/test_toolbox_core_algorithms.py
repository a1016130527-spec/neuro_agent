import pytest


@pytest.mark.unit
def test_threshold_matrix_and_graph_metrics():
    np = pytest.importorskip("numpy")
    server = pytest.importorskip("server")

    tb = server.NeuroToolbox()
    mat = np.array([[0.1, 0.6, 0.0], [0.6, 0.0, 0.8], [0.0, 0.8, 0.2]])

    thr = tb.threshold_matrix(input=mat, threshold=0.5)
    assert thr.shape == (3, 3)
    assert thr[0, 0] == 0
    assert thr[0, 1] == pytest.approx(0.6)

    metrics = tb.compute_graph_metrics(input=thr, metrics=["small_worldness"])
    assert "clustering_coefficient" in metrics
    assert "characteristic_path_length" in metrics
    assert "sigma_small_worldness" in metrics
