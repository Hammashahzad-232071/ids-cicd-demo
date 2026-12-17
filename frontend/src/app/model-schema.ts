export const FEATURES: string[] = [
  "Init_Win_bytes_forward",
  "Flow IAT Max",
  "Max Packet Length",
  "Avg Bwd Segment Size"
];

export const SAMPLES: Record<string, Record<string, number>> = {
  "BENIGN": {
    "Init_Win_bytes_forward": -1.0,
    "Flow IAT Max": 115.0,
    "Max Packet Length": 56.0,
    "Avg Bwd Segment Size": 56.0
  },
  "DoS Hulk": {
    "Init_Win_bytes_forward": 251.0,
    "Flow IAT Max": 980.0,
    "Max Packet Length": 0.0,
    "Avg Bwd Segment Size": 0.0
  }
};
