-- Which router decided an auto run ("chat <model>", "systemone <model> <threshold>"), so that
-- evals of the same dataset with different routers are reported apart (NULL before).
ALTER TABLE eval_results ADD COLUMN router text;
