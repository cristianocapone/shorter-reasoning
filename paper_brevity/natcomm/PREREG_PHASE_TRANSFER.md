# Transfer of length-based accuracy predictions on MATH

Prepared 2026-12-01 before running the three checkpoints on this cohort for this test. Development used MATH-500 forced-answer data, including the outcomes used to select DLER, the length penalty and the 1,024-token horizon. The new cohort is a transfer to other problems for these checkpoints. Qwen replay students were previously tested on the 4,500-problem pool.

## Cohort and predictions

Use 1,200 distinct IDs from the 4,500 MATH test problems outside MATH-500. Within subject and level, assign proportional quotas by largest remainder (lexicographic strata break ties) and select by SHA-256 of the UTF-8 string `phase-transfer-20261201/` followed by the problem ID. Input SHA-256 de470032a14662dea718bc95142649e3e0733264a91104f9971a0754c674bdd2. Output IDs SHA-256 d7df5bcc572b85daa9b2c78d72c8ddf8e9107063589aced7097adb1fe9825f3c.

Use the same cached R1-Distill-Qwen-1.5B reference, DLER-R1-1.5B-Research and Arora alpha 0.2 checkpoints as in PREREG_EXTERNAL. Fix the drift factors at 4.340 and 1.000, respectively. Fix the two median factors at 2788.5/1536.5 and 2788.5/1272.5. For each factor k, predict the gain relative to the reference as A_base(1024*k) minus A_base(1024), interpolating linearly in log2 budget. Measure the baseline at 1024, 2048, 4096 and 8192 tokens. The interpolation stays within these observations.

## Collection and blind order

Four attempts per problem per arm, bfloat16, seed 0, temperature 0.6, top-p 0.95, top-k disabled, original R1-family MATH prompt, thinking prefill, original boxed-answer grader and forced-answer instruction with up to 1024 answer tokens. Generate the base up to 8192 and the two methods up to 1024, then elicit final answers on the archived prefixes. A naturally finished attempt retains its original scored answer. Use the same context setting as the original external evaluation (18432 floor). Keep all planned problems including failures in accuracy. Missing or invalid records require resumption, or an incomplete study if unrecoverable.

Log hashes of protocol, IDs, data, analysis, launch and generation code before the baseline job. Freeze the four numerical predictions and log their hash after baseline scoring and before starting either method. The analysis treats frozen MATH-500 factors as fixed. Resume the same runs with the original settings after operational interruptions. Stop after all three arms. No interim hypothesis tests.

## Endpoints

For each method compute its observed mean forced-accuracy gain in percentage points over the reference at 1024. The primary statistic is absolute error of the median prediction minus absolute error of the drift prediction for DLER. Compute the two errors on the cohort means. Bootstrap 1200 problems with replacement, maintaining all arms, budgets and samples for each drawn problem, recomputing baseline predictions and observed gain in each resample (10000 draws, numpy default_rng(0), percentile 95% interval). H1 is supported if the lower limit is positive. For the length penalty, a secondary prediction is supported if the upper limit of the same statistic is negative. Report both absolute errors and their difference with its interval, including null or contrary outcomes. Claims concerning the secondary contrast alone are labelled secondary. No model selection or factor refitting on this cohort.
