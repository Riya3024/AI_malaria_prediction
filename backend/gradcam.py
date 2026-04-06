import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import torchvision

# Load model
model = torchvision.models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("malaria_cnn.pth", map_location="cpu"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# GradCAM function
def generate_gradcam(image_path):

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    # Hook last conv layer
    layer = model.layer4
    layer.register_forward_hook(forward_hook)
    layer.register_backward_hook(backward_hook)

    output = model(img_tensor)

    pred_class = torch.argmax(output)

    model.zero_grad()

    output[0, pred_class].backward()

    grad = gradients[0]
    act = activations[0]

    weights = torch.mean(grad, dim=(2,3))

    cam = torch.zeros(act.shape[2:], dtype=torch.float32)

    for i,w in enumerate(weights[0]):
        cam += w * act[0,i,:,:]

    cam = torch.relu(cam)

    cam = cam / torch.max(cam)

    cam = cam.detach().numpy()

    cam = cv2.resize(cam,(128,128))

    img_np = np.array(img.resize((128,128)))

    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)

    overlay = heatmap * 0.4 + img_np

    output_path = "gradcam_result.png"

    cv2.imwrite(output_path, overlay)

    return output_path