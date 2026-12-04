# Independent fixture review

Reviewer: gpt-6-astra/xhigh /root/clef_suite_review, CPU only. Reviewed generator,
local request/label fixtures, known distributions, inventory probes and scorer.
No model run, no learned ground truth and no benchmark score claimed.

Initial96-case review found no wrong explicit-rule label or gold leakage. It
identified missing held-out routing-outage/refund-manual/incident-severity2
branches and all-true stock labels. Parent added three translated held-out
families, yielding102local cases, and stock<5 cases. Second review found all
shipping branches had become standard; parent selected row0 for inventory24,
restoring padded+false-stock coverage. Parent's final check asserts both branches.

Independent scorer test found35 teacher distributions with tied maxima;
31 recorded labels disagreed with schema-first tie breaking despite exact
probability predictions. Parent changed the local metric to membership in the
gold-maximizer set and explicitly retained recorded-label equality separately.
Final synthetic exact-gold predictions score1 for every suite and all NaN
negative controls fail. These are evaluator checks, not model-quality results.

Translation pairs share splits. Dev/test share workflow/rule templates, so
this is held-out example coverage, not unseen-workflow generalization. Pair
translations are correlated, not independent statistical samples. Rule labels
are authored/reviewed; teacher distributions are separate and not factual gold.
