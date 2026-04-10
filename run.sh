#!/bin/bash
echo "================================================"
echo "Network Intrusion Detection System - Quick Run"
echo "================================================"
echo ""

echo "[1/2] Installing dependencies..."
pip install -r requirements.txt
echo ""

echo "[2/2] Running the project..."
python network_ids.py

echo ""
echo "================================================"
echo "Project execution completed!"
echo "================================================"
