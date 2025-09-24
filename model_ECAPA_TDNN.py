import torch
from speechbrain.pretrained import EncoderClassifier

# Load pretrained ECAPA-TDNN
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa"
)

# Dummy input 1 giây 16kHz để export (real audio sẽ variable)
dummy_input = torch.randn(1, 16000)

# Export sang ONNX với dynamic_axes
torch.onnx.export(
    classifier.modules.model,   # ECAPA-TDNN module
    dummy_input,
    "ecapa_tdnn.onnx",
    input_names=["input"],
    output_names=["embedding"],
    opset_version=16,
    dynamic_axes={"input": {1: "num_samples"}}  # cho phép audio variable length
)

print("ECAPA-TDNN exported to ecapa_tdnn.onnx successfully!")
