# Validation pilot

```
                 EM  precision    recall        F1  invalid_json  invalid_id  invalid_output  abstention_accuracy  false_abstention  latency_ms  fallback  coverage
random        0.148   0.192000  0.167400  0.174600           0.0         0.0             0.0                  NaN             0.000    0.022113       0.0       1.0
recency       0.164   0.206000  0.182833  0.189733           0.0         0.0             0.0                  NaN             0.000    0.243169       0.0       1.0
bm25          0.150   0.393667  0.646700  0.461700           0.0         0.0             0.0                  NaN             0.238    0.084657       0.0       1.0
bm25_recency  0.308   0.442000  0.368233  0.390400           0.0         0.0             0.0                  NaN             0.238    0.132478       0.0       1.0
rule_based    0.612   0.680000  0.646700  0.657614           0.0         0.0             0.0                  NaN             0.320    0.172342       0.0       1.0
method        errors               
bm25          boundary_case             36
              false_abstention         119
              over_selection           269
              temporal_mismatch        293
              under_selection          135
              wrong_newest              66
bm25_recency  boundary_case             51
              false_abstention         119
              temporal_mismatch        160
              under_selection          207
              wrong_newest              66
random        boundary_case             62
              temporal_mismatch        404
              under_selection           96
              wrong_newest              67
recency       boundary_case             61
              temporal_mismatch        397
              under_selection           96
              wrong_newest             397
rule_based    boundary_case              9
              false_abstention         160
              relevance_filter_miss    194
              under_selection          194
```

Tags overlap. Wrong newest is a descriptive association. Mapping failures excluded before sampling. Review pending.