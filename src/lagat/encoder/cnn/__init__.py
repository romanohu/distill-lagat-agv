from .basic import CNN


def get_cnn(
    cnn_mode,
    cnn_num_input_channels,
    cnn_num_channels,
    cnn_output_size,
    convW,
    convH,
    num_strides=None,
    nMaxPoolFilterTaps=2,
    numMaxPoolStride=2,
    batch_norm=True,
):
    key = str(cnn_mode).lower()
    if key in {"basic-cnn", "basic", "cnn"}:
        if num_strides is None:
            num_strides = [1] * (len(cnn_num_channels) - 1)
        cnn = CNN(
            num_channels=cnn_num_channels,
            num_strides=num_strides,
            convW=convW,
            convH=convH,
            nMaxPoolFilterTaps=nMaxPoolFilterTaps,
            numMaxPoolStride=numMaxPoolStride,
            embedding_sizes=[cnn_output_size],
            batch_norm=batch_norm,
        )
        return cnn
    raise ValueError(f"Unsupported cnn_mode: {cnn_mode}.")
