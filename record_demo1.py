import time
import cv2
import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
import torch
from driving_env import DrivingEnv
from stable_baselines3 import PPO

# 1. Initialize environment and model
env = DrivingEnv()
model = PPO.load("ppo_driving")

# 2. Extract the CNN sequential layer container from the Stable-Baselines3 Policy
cnn_container = model.policy.features_extractor.cnn
cnn_container.eval()
first_conv_layer = cnn_container

obs, _ = env.reset()

print("Launching MuJoCo Viewer and Crystal-Clear Vision Overlay... Press ESC to quit.")

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

    while viewer.is_running():

        # Predict the action using the standard SB3 API (uses the 84x84 obs)
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, _, _ = env.step(action)

        # --- LIVE CNN FEATURE EXTRACTION ---
        # Convert observation from (84, 84, 3) to a PyTorch float tensor
        obs_tensor = torch.as_tensor(obs).float().to(model.device)
        obs_tensor = obs_tensor.permute(2, 0, 1).unsqueeze(0) / 255.0

        # Feed forward explicitly through ONLY the first Conv2d layer block
        with torch.no_grad():
            feature_maps = first_conv_layer(obs_tensor)

        # Isolate positive activations using a manual ReLU step
        act = torch.relu(feature_maps).squeeze(0).cpu().numpy()

        # Use maximum activation to keep individual features prominent and distinct
        heatmap = np.max(act, axis=0)
        
        # Scale to full 0-255 contrast range dynamically
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max - h_min > 0.001:
            heatmap = ((heatmap - h_min) / (h_max - h_min) * 255.0).astype(np.uint8)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.uint8)

        # --- CRITICAL FIX FOR BLURRY IMAGE ---
        # 1. Instead of using the compressed 84x84 obs, render a fresh high-res image directly from MuJoCo!
        env.renderer.update_scene(env.data, camera="front_cam")
        high_res_raw_img = env.renderer.render()  # This grabs the original uncompressed image size (320x240)
        
        # 2. Scale the underlying environment frame up to crisp widescreen proportions
        img_bgr = cv2.cvtColor(high_res_raw_img, cv2.COLOR_RGB2BGR)
        img_resized = cv2.resize(img_bgr, (800, 450), interpolation=cv2.INTER_CUBIC)

        # 3. Use bilinear interpolation to smooth only the heatmap values, while keeping the background image crisp
        heatmap_resized = cv2.resize(heatmap, (800, 450), interpolation=cv2.INTER_LINEAR)
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

        # 4. Blend the heatmap cleanly onto the sharp background view
        combined_view = cv2.addWeighted(img_resized, 0.70, heatmap_color, 0.30, 0)
        # --------------------------------------------

        # Display the crisp unified tracking window
        cv2.imshow("Agent Core Attention (Live Sharp Overlay)", combined_view)

        viewer.sync()
        time.sleep(0.1)

        # Allow windows to compute updates; quit loop if ESC (key 27) is hit
        if cv2.waitKey(1) == 27:
            break

        if done:
            if env.data.qpos[0] > 60:
                print("SUCCESS")
            else:
                print("COLLISION")
            break

cv2.destroyAllWindows()
