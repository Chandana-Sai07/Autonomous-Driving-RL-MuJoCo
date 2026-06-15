# Autonomous Driving using Reinforcement Learning in MuJoCo

## Overview

A vision-based autonomous driving agent trained using PPO (Proximal Policy Optimization) in MuJoCo.

The vehicle uses a front-facing camera to perceive the environment and learns to:

* Follow the road
* Avoid obstacles
* Stay within lane boundaries
* Reach the destination safely

## Features

* MuJoCo simulation environment
* Front camera perception
* PPO reinforcement learning
* Random obstacle generation
* Lane following
* Obstacle avoidance
* Goal reaching

## Technologies

* Python
* MuJoCo
* Gymnasium
* Stable-Baselines3
* OpenCV
* NumPy

## Run Training

python train.py

## Run Demo

python record_demo.py
