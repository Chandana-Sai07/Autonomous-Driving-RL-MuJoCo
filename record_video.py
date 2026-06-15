import time
import cv2
import gymnasium as gym
import mujoco
import numpy as np
import torch
from driving_env import DrivingEnv
from stable_baselines3 import PPO

# 1. Load environment and model
env = DrivingEnv()
model = PPO.load("ppo_driving")

# 2. Extract the CNN sub-layers sequentially
cnn_seq = model.policy.features_extractor.cnn
cnn_seq.eval()

layer1_conv = cnn_seq[0]  # First Conv2d
layer2_conv = cnn_seq[2]  # Second Conv2d
layer3_conv = cnn_seq[4]  # Third Conv2d

obs, _ = env.reset()

# Define panel sizing (Each panel is 400x300 -> Total dashboard grid is 800x600)
TILE_W, TILE_H = 400, 300
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter('sharp_2x2_feature_dashboard.mp4', fourcc, 10.0, (800, 600))

def extract_layer_panel(f_maps, title):
    """Processes raw tensor channels into a sharp, unblurred 400x300 block visualization."""
    act = torch.relu(f_maps).squeeze(0).detach().cpu().numpy().astype(np.float32)
    heatmap = np.max(act, axis=0) # Keeps features sharp and prominent
    
    # Full contrast normalization range
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max - h_min > 0.001:
        heatmap = ((heatmap - h_min) / (h_max - h_min) * 255.0).astype(np.uint8)
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.uint8)
        
    # CRITICAL: INTER_NEAREST forces the perfectly sharp block cells from your screenshot
    resized_map = cv2.resize(heatmap, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
    color_map = cv2.applyColorMap(resized_map, cv2.COLORMAP_JET)
    
    # Add high-contrast label headers
    cv2.putText(color_map, title, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return color_map

print("Running sharp 2x2 Dashboard... Press ESC in the OpenCV window to close.")
done = False

try:
    with torch.no_grad():
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Convert observation to PyTorch tensor format
            obs_tensor = torch.as_tensor(obs).float().to(model.device).permute(2, 0, 1).unsqueeze(0) / 255.0

            # Step forward through individual layer nodes sequentially
            out_l1 = layer1_conv(obs_tensor)
            out_l2 = layer2_conv(torch.relu(out_l1))
            out_l3 = layer3_conv(torch.relu(out_l2))

            # --- PANEL 1: SHARP HIGH-RESOLUTION ORIGINAL CAMERA ---
            env.renderer.update_scene(env.data, camera="front_cam")
            raw_cam = env.renderer.render()  # Grabs crisp, original uncompressed frame size
            cam_bgr = cv2.cvtColor(raw_cam, cv2.COLOR_RGB2BGR)
            panel_cam = cv2.resize(cam_bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_CUBIC)
            cv2.putText(panel_cam, "1. FRONT CAMERA (INPUT)", (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # --- PANELS 2, 3, 4: SHARP BLOCK EXTRACTIONS ---
            panel_l1 = extract_layer_panel(out_l1, "2. LAYER 1: EDGES (20x20)")
            panel_l2 = extract_layer_panel(out_l2, "3. LAYER 2: SHAPES (9x9)")
            panel_l3 = extract_layer_panel(out_l3, "4. LAYER 3: COORDS (7x7)")

            # Stitch panels together into a 2x2 grid layout dashboard
            top_row = np.hstack((panel_cam, panel_l1))
            bottom_row = np.hstack((panel_l2, panel_l3))
            dashboard = np.vstack((top_row, bottom_row))

            # Save frame and render to window system
            video_writer.write(dashboard)
            cv2.imshow("Sharp 2x2 Feature Dashboard Grid", dashboard)
            
            if cv2.waitKey(1) == 27:  # Quit if escape key is pushed
                break
finally:
    video_writer.release()
    cv2.destroyAllWindows()
    try:
        env.renderer.close()
    except Exception:
        pass

print("\n[SUCCESS] Sharp 2x2 dashboard video recorded as 'sharp_2x2_feature_dashboard.mp4'")
