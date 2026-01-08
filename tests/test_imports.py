def test_imports():
    import music_ed_cnnlstm
    from music_ed_cnnlstm.model import build_cnn_lstm
    m = build_cnn_lstm()
    assert m is not None
