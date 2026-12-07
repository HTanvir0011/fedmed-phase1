"""Text of the FedCLASP manuscript (Springer Nature, two columns). Markup in paragraphs: **bold**, *italic*, $math$
(italic; _{sub} and ^{sup} inside), [@key] or [@a; @b] citations (numbered by first appearance), and {T:name} for a
number read from the statistics tables by build_paper.py."""
from omml import bar, frac, hat, nary, omath, par, r, sub, subsup, sup, t

TITLE = ('FedCLASP: label-aware federated adaptation of a segmentation foundation model for automatic CT '
         'segmentation from partially labelled sites')
AUTHORS = '[Author One]¹*, [Author Two]¹ and [Supervisor Name]¹'
AFFIL = ['¹[Department], [University], [City], [Country].']
CORR = '*Corresponding author. E-mail: [corresponding.author@institution.edu]'

ABSTRACT = [
    ('Purpose', 'Hospitals annotate different subsets of anatomical structures and usually cannot pool their scans. We '
                'asked whether a promptable segmentation foundation model can be adapted by federated learning across '
                'such partially labelled sites into an automatic multi-structure CT segmenter that needs no human prompt.'),
    ('Methods', 'FedCLASP adapts the Segment Anything Model (ViT-B) with low-rank adapters and one learnable class token per '
                'structure. Each site trains only the structures it annotates; the server averages each class token only '
                'over the sites that annotate it and reweights each structure’s loss by the inverse of its annotated data '
                'share; the global model of each round distils the structures a site does not annotate; and a presence and '
                'localisation head lets the model prompt itself at deployment. We compared FedCLASP with eleven baselines '
                'in two scenarios with three seeds each: three TotalSegmentator v3 institutions under a clinical '
                'partial-label protocol (S-A; 117 structures; 109 test scans; primary endpoint specified in advance) and '
                'a federation of four public CT datasets (S-B; 160 test scans).'),
    ('Results', 'In S-A, FedCLASP raised automatic Dice per patient over FedAvg from 0.271 to 0.305 (difference 0.034, '
                '95% CI 0.028 to 0.040; Holm-adjusted p < 10⁻¹⁴), met the pre-specified endpoint, and outperformed every '
                'other federated method. The gain was largest on structures that the patient’s own site never annotated '
                '(0.052). In S-B, FedCLASP was 0.052 below FedAvg (0.353 vs 0.405) and lower at every dataset; removing the '
                'loss reweighting recovered half of this gap. All federated methods remained far below centralised '
                'training (0.418 in S-A), per-site training (0.574 in S-B) and a fully supervised 3D nnU-Net (0.865).'),
    ('Conclusion', 'Label-aware aggregation and distillation transfer knowledge between partially labelled sites of one '
                   'cohort, but not across heterogeneous datasets, where annotation-frequency reweighting is harmful. '
                   'Automatic prompting, not federation, is the main limitation of foundation-model-based whole-body '
                   'segmentation.'),
]
KEYWORDS = ['Federated learning', 'Segment Anything Model', 'Partial labels', 'Low-rank adaptation', 'CT segmentation',
            'Knowledge distillation']

EQ = {
    'pi': omath(sub(r('p'), r('k')), t(' = '), frac(sub(r('n'), r('k')), r('n')), t(',      '), sub(r('π'), r('c')), t(' = '),
                nary('∑', r('k') + t(' : ') + r('c') + t(' ∈ ') + sub(r('L'), r('k')), '', sub(r('p'), r('k')))),
    'dilution': omath(subsup(r('t'), r('c'), t('FedAvg')), t(' = '), sub(r('t'), r('c')), t(' + '), sub(r('π'), r('c')),
                      t(' '), sub(bar(r('Δ')), r('c')), t(',      '), subsup(r('t'), r('c'), t('label-aware')), t(' = '),
                      sub(r('t'), r('c')), t(' + '), sub(bar(r('Δ')), r('c'))),
    'tokens': omath(sub(r('t'), r('c')), t(' ← '),
                    frac(nary('∑', r('k') + t(' : ') + r('c') + t(' ∈ ') + sub(r('L'), r('k')), '',
                              sub(r('p'), r('k')) + t(' ') + subsup(r('t'), r('c'), par(r('k')))),
                         nary('∑', r('k') + t(' : ') + r('c') + t(' ∈ ') + sub(r('L'), r('k')), '', sub(r('p'), r('k'))))),
    'loss': omath(sub(r('ℒ'), r('k')), t(' = '),
                  nary('∑', r('c') + t(' ∈ ') + sub(r('L'), r('k')), '', sub(r('w'), r('c')) + t(' ') + sub(r('ℓ'), r('c'))),
                  t(' + '), sub(r('λ'), t('d')), t(' '), subsup(r('ℒ'), r('k'), t('kd'))),
    'unbiased': omath(nary('∑', r('k'), '', sub(r('p'), r('k')) +
                           nary('∑', r('c') + t(' ∈ ') + sub(r('L'), r('k')), '', sub(r('w'), r('c')) + t(' ') + sub(r('g'), r('c')))),
                      t(' = '), nary('∑', r('c'), '', sub(r('π'), r('c')) + t(' ') + sub(r('w'), r('c')) + t(' ') + sub(r('g'), r('c')))),
    'dice': omath(sub(r('D'), r('i')), t(' = '), frac(t('1'), t('|') + sub(r('C'), r('i')) + t('|')),
                  nary('∑', r('c') + t(' ∈ ') + sub(r('C'), r('i')), '',
                       t('Dice') + par(sub(hat(r('y')), r('ic')) + t(', ') + sub(r('y'), r('ic'))))),
}

# Algorithm 1: (level, text) lines; level 0 = top, 'in'/'out' rows first
ALG_TITLE = 'Algorithm 1 One FedCLASP training round'
ALG_IO = [('Input:', 'global model (encoder and decoder LoRA, presence head, class tokens $t_{c}$); sites $k$ with label sets '
                     '$L_{k}$ and data shares $p_{k}$; loss weights $w_{c}$ = 1/$π_{c}$ (Eq. 4)'),
          ('Output:', 'the next global model')]
ALG = [(0, 'From round 2: keep a frozen copy of the global model as teacher'),
       (0, '**for** each site $k$ **do**'),
       (1, 'Start from the global model; **repeat** 100 steps:'),
       (2, 'Draw one axial slice of a training scan and up to 16 prompts for structures in $L_{k}$: '
           'tight box, shifted box, loose box or token only'),
       (2, 'Mask loss on prompts with a non-empty target; presence and coarse-map losses over all of $L_{k}$; each '
           'structure weighted by $w_{c}$'),
       (2, 'Distil up to 4 structures not in $L_{k}$ that the teacher finds on the slice (presence > 0.9)'),
       (2, 'AdamW step on the trainable parameters'),
       (1, 'Send the trainable parameters to the server'),
       (0, '**end for**'),
       (0, 'Average LoRA factors and the head over all sites, weighted by $p_{k}$'),
       (0, 'Average each $t_{c}$ and presence query only over the sites with $c ∈ L_{k}$ (Eq. 3)')]

# body blocks: ('h1'|'h2'|'p'|'bullets'|'eq'|'fig'|'table'|'alg'|'cols1'|'cols2', ...)
BODY = [
    ('h1', '1 Introduction'),
    ('p', 'Automatic segmentation of many anatomical structures in computed tomography (CT) supports radiotherapy '
          'planning, surgical planning, body-composition analysis and population studies. Fully supervised 3D networks '
          'such as nnU-Net [@isensee2021] and TotalSegmentator [@wasserthal2023] reach high accuracy when one '
          'institution owns a large, completely labelled training set. In practice, the data needed to train such '
          'models are spread over hospitals that cannot share patient images, and each hospital annotates only what '
          'its own clinical work requires: a musculoskeletal department labels bones and muscles, an abdominal '
          'radiology group labels organs and vessels, a kidney clinic labels kidneys and their lesions.'),
    ('p', 'Federated learning (FL) trains a shared model without moving images: sites train locally and a server '
          'aggregates their parameter updates [@mcmahan2017; @rieke2020; @sheller2020; @kaissis2020]. Two developments '
          'make FL attractive for multi-structure segmentation. First, segmentation foundation models such as the '
          'Segment Anything Model (SAM) [@kirillov2023] and its medical adaptations [@ma2024medsam] can be adapted '
          'with few trainable parameters, for example with low-rank adapters (LoRA) [@hu2022lora], which keeps '
          'communication small. Second, federated LoRA methods now decide which adapter parts to share or keep local '
          '[@sun2024ffa; @guo2025fedsa; @zhao2026iat]. However, federated foundation-model studies have so far '
          'assumed that every site annotates the same structures, and most evaluate with prompts derived from the '
          'reference mask [@fedmedlora; @fedfms2024]. In our own preliminary study with the same backbone, Dice per '
          'patient over 117 structures fell from 0.892 with ground-truth box prompts to 0.586 with one practical 3D box '
          'per structure, while TotalSegmentator reached 0.885 without any prompt. A clinically useful federated '
          'foundation model therefore has to (i) learn from sites with different label sets and (ii) segment without '
          'a human prompt.'),
    ('p', 'Federated learning with partial labels has been studied for convolutional networks trained from scratch. '
          'Fed-MENU trains one encoder branch per organ that only the annotating sites update [@xu2023fedmenu], and '
          'ConDistFL distils the global model’s predictions for unannotated organs into each site [@wang2023condistfl]. '
          'These methods handle up to a few organs, and their cost grows with the number of organs or sites. Whether '
          'their ideas carry over to a promptable foundation model with more than one hundred structures, and whether '
          'the benefits survive the heterogeneity of real multi-dataset federations, is unknown.'),
    ('p', 'We study this question with FedCLASP (Federated Class-token, Label-Aware Self-Prompting). Its unit of '
          'federation is the class prompt: a learnable token per structure tells SAM what to segment, and tokens are '
          'aggregated only where they were trained. Our contributions are:'),
    ('bullets', [
        '**Method.** A federated adaptation of SAM in which sites train only their own structures, class tokens are '
        'averaged over annotating sites only, losses are reweighted by the inverse annotated data share, the global '
        'model distils unannotated structures, and a presence and localisation head lets the model prompt itself.',
        '**Analysis.** Two short propositions that show why plain federated averaging dilutes the update of a rarely '
        'annotated structure and under which assumption the reweighting makes the federated objective equal to '
        'training with every label.',
        '**Evaluation.** A comparison with eleven baselines, including federated LoRA and partial-label methods, in '
        'two scenarios with three seeds each: institutions of TotalSegmentator v3 under a clinical partial-label '
        'protocol, with a primary endpoint fixed before the main runs, and a federation of four public CT datasets.',
        '**Findings.** FedCLASP meets its primary endpoint within one cohort but fails across datasets; an ablation '
        'traces half of the failure to the loss reweighting. We report both results with equal weight.']),

    ('h1', '2 Related work'),
    ('h2', '2.1 Federated learning with segmentation foundation models'),
    ('p', 'FedMed-LoRA adapts the attention and MLP layers of SAM’s image encoder with LoRA and averages the factors '
          'across sites [@fedmedlora]; we use its encoder adaptation as our backbone. FedFMS federates full SAM weights or '
          'adapters [@fedfms2024]. FFA-LoRA freezes one LoRA factor to reduce the aggregation error [@sun2024ffa], '
          'FedSA-LoRA shares one factor and keeps the other local [@guo2025fedsa], and IAT chooses which factor to share '
          'per module from the type of shift [@zhao2026iat]. All of these assume one shared label set, and most rely on '
          'reference-derived box prompts or a fixed point grid.'),
    ('h2', '2.2 Learning from partially labelled data'),
    ('p', 'In centralised training, partially labelled datasets are combined with conditional networks such as DoDNet '
          '[@zhang2021dodnet] or with marginal and exclusion losses [@shi2021marginal]. In FL, Fed-MENU uses per-organ '
          'encoders [@xu2023fedmenu], ConDistFL conditional distillation from the global model [@wang2023condistfl], '
          'and further work uses inter-organ dependencies or several teachers [@wan2024fediod; @kim2024]. These '
          'methods were designed for convolutional networks and small label sets. In our backbone, a per-class '
          'aggregation in the spirit of Fed-MENU and a distillation in the spirit of ConDistFL become two of '
          'FedCLASP’s components, which lets us test each one alone.'),
    ('h2', '2.3 Many-class and automatic segmentation'),
    ('p', 'Centralised many-class models include TotalSegmentator [@wasserthal2023], MultiTalent [@ulrich2023multitalent], '
          'the CLIP-driven universal model [@liu2023universal], SAT with text prompts [@zhao2025sat] and VISTA3D with an '
          'automatic mode [@he2025vista3d]. SAMCT and MaskSAM prompt SAM with class information or generated boxes '
          '[@lin2025samct; @xie2025masksam]. Our presence and localisation head follows query-based detectors '
          '[@carion2020detr; @cheng2021maskformer] and the object-score head of SAM 2 [@ravi2024sam2]. None of these models '
          'is trained federatively from partially labelled sites.'),

    ('h1', '3 Methods'),
    ('p', 'Figure 1 gives an overview of FedCLASP: what the sites train, what the server aggregates, and how the final '
          'model segments a new scan without a human prompt.'),
    ('fig', 'fig1_overview', 'full',
     '**Fig. 1** Overview of FedCLASP. Each site trains only the structures it annotates (C1), with losses reweighted by '
     'the inverse annotated share (C2) and with distillation of the structures it does not annotate from the previous '
     'global model (C3). The server averages the low-rank adapters over all sites and each class token only over the '
     'sites that annotate the structure (C2). At deployment the model prompts itself in two stages.'),
    ('h2', '3.1 Problem setting'),
    ('p', 'Sites $k$ = 1, …, $K$ hold $n_{k}$ labelled training slices and annotate a label set $L_{k}$ ⊆ $C$ of the '
          '$|C|$ = 117 structures; structures outside $L_{k}$ may be visible in a scan but are unlabelled. With '
          '$n$ = Σ$_{k}$ $n_{k}$ we define the data share of a site and the annotated share of a structure as'),
    ('eq', 'pi', 1),
    ('p', 'The goal is one model that segments every structure at every site without a human prompt, without sharing '
          'images and without assuming that a structure missing from a label set is absent from the scan.'),
    ('h2', '3.2 Backbone and class tokens (C1)'),
    ('p', 'We use SAM ViT-B [@kirillov2023] with frozen pretrained weights. Following FedMed-LoRA [@fedmedlora], rank-8 '
          'LoRA adapters [@hu2022lora] are added to the attention and MLP layers of the image encoder; we add rank-4 '
          'LoRA to the query and value projections of the seven attention layers of the mask decoder. Each structure '
          '$c$ has a learnable 256-dimensional class token $t_{c}$ that is appended to SAM’s sparse prompt tokens. A '
          'prompt is a class token, optionally with a box. During training, each prompt comes with a tight box from '
          'the reference (probability 0.4), a box shifted by up to 20 pixels (0.2), the slice’s section of the '
          'structure’s 3D box (0.2) or no box at all (0.2), so that the decoder learns the prompts it will meet when '
          'it prompts itself. Because SAM decodes one binary mask per prompt, a structure that a site does not annotate '
          'is never trained as background: partial labels cause no label conflict.'),
    ('h2', '3.3 Presence and localisation head'),
    ('p', 'Automatic segmentation needs to know which structures are on a slice and where. A light head, in the style '
          'of query-based detectors [@carion2020detr; @cheng2021maskformer], lets each class query attend once to the '
          'image embedding and reads out a presence logit and a coarse 64 × 64 mask. The class queries are the class '
          'tokens, detached so that detection does not disturb segmentation, plus learnable per-class offsets. The '
          'head is trained on every structure that the site annotates: a structure in $L_{k}$ that is absent from a '
          'slice is a negative example, and a structure outside $L_{k}$ gives no signal. The mask loss is applied only '
          'to prompts with a non-empty target, because a soft Dice loss on empty targets drove token-only prompts to '
          'predict nothing in our pilot runs. The head is trained with three times the base learning rate. The local '
          'objective of site $k$ is'),
    ('eq', 'loss', 2),
    ('p', 'where ℓ$_{c}$ = ℒ$_{c}^{mask}$ + $λ_{p}$ ℒ$_{c}^{pres}$ + $λ_{l}$ ℒ$_{c}^{loc}$ is the loss of structure $c$: '
          'binary cross-entropy plus soft Dice on the decoded mask (ℒ$^{mask}$), the binary cross-entropy of the '
          'presence logit (ℒ$^{pres}$) and ten times the cross-entropy plus the soft Dice of the coarse mask against '
          'each grid cell’s share of the structure (ℒ$^{loc}$). ℒ$^{kd}$ is the distillation term of Sect. 3.5, '
          '$λ_{p}$ = $λ_{l}$ = 1 and $λ_{d}$ = 0.5. The weights $w_{c}$ equal 1 in plain FedAvg and 1/$π_{c}$ in '
          'FedCLASP.'),
    ('h2', '3.4 Label-aware aggregation and reweighting (C2)'),
    ('p', 'The server averages the LoRA factors and the shared head weights of all sites, weighted by $p_{k}$ and factor '
          'by factor [@mcmahan2017; @fedmedlora]. Class tokens and the per-class query offsets are instead averaged only '
          'over the sites that annotate the structure:'),
    ('eq', 'tokens', 3),
    ('p', '**Proposition 1 (token dilution).** A class token receives gradients only from prompts of its own '
          'structure. If the annotating sites move $t_{c}$ by $Δ̄_{c}$ on average, plain FedAvg returns '
          '$t_{c}$ + $π_{c}$ $Δ̄_{c}$, while Eq. (3) returns $t_{c}$ + $Δ̄_{c}$. FedAvg therefore shrinks the '
          'effective learning rate of structure $c$ by its annotated share, for example to one third for a structure '
          'labelled at one of three equally sized sites.'),
    ('p', '**Proposition 2 (unbiased shared update).** Let $g_{c}$ be the expected gradient of structure $c$’s loss with '
          'respect to the shared parameters and assume that it is the same at every site that annotates $c$. Then the '
          'sample-weighted aggregate of the local gradients satisfies'),
    ('eq', 'unbiased', 4),
    ('p', 'so that the weights $w_{c}$ = 1/$π_{c}$ turn the federated update into Σ$_{c}$ $g_{c}$, the gradient of '
          'training with every label, whereas $w_{c}$ = 1 down-weights rarely annotated structures by $π_{c}$. Both '
          'proofs take a few lines '
          '(Appendix A). The assumption of Proposition 2 is the weak point: it fails when the sites that annotate a '
          'structure see systematically different images. We normalise the weights so that their mean over annotated '
          '(structure, sample) pairs is one.'),
    ('h2', '3.5 Prompt-space distillation (C3)'),
    ('p', 'From the second round on, the global model at the start of the round acts as a frozen teacher. On each '
          'training slice, it decodes the structures that the site does not annotate from their tokens alone. For at '
          'most four structures that the teacher detects with presence probability above 0.9, the local model matches '
          'the teacher’s presence, coarse map and mask. Distilling only confident positives avoids teaching absence '
          'where the teacher is unsure; an earlier variant that also distilled the teacher’s negatives held presence '
          'learning at chance level in our pilots. The cost is one additional encoder pass of the teacher per step '
          '(about one third more training time) and does not grow with the number of structures or sites, unlike '
          'per-organ teachers [@kim2024]. Algorithm 1 summarises one training round.'),
    ('alg',),
    ('h2', '3.6 Automatic self-prompting at deployment'),
    ('p', 'For each axial slice, the image encoder runs once. In stage 1, every class query yields a presence '
          'probability; structures above 0.3 whose coarse map peaks above 0.05 are kept, and the box around the main '
          'component of the coarse map (pixels above half its peak, capped at 0.5; components below 10% of the largest '
          'removed; 10% margin) becomes their prompt. In stage 2, SAM decodes each kept structure from its token and box, '
          'and each pixel takes the structure with the highest positive logit. The presence threshold was chosen on '
          'validation scans of the pilot runs. No reference information enters this mode.'),

    ('h1', '4 Experimental setup'),
    ('h2', '4.1 Scenario S-A: institutions of TotalSegmentator v3'),
    ('p', 'TotalSegmentator v3 contains CT scans from clinical routine with reference masks of 117 structures '
          '[@wasserthal2023; @tsv3]. We formed sites from its metadata: institute J (adults), the scans without an '
          'institute (mostly children) and the remaining institutes merged (other), and used the official training, '
          'validation and test splits (Table 1). Under the clinical protocol P1, J annotates musculoskeletal, '
          'neurological and thoracic structures and thoracic vessels (95 structures), the paediatric group abdominal '
          'organs and vessels (22), and the other institutes abdominal and thoracic structures and vessels (42). Every '
          'structure is annotated at one site at least, and 42 at more than one. Because every scan has the complete '
          'reference, each patient can also be scored on structures that its own site never annotated.'),
    ('table', 'datasets'),
    ('h2', '4.2 Scenario S-B: a federation of four public datasets'),
    ('p', 'In S-B each dataset is a site: TotalSegmentator v3 (all 117 structures), AMOS CT [@ji2022amos] (14 abdominal '
          'structures; the prostate and uterus label was not used), KiTS23 [@heller2023kits] (left and right kidney with '
          'tumour, and kidney cysts; 4 structures) and Pediatric-CT-SEG [@jordan2022pediatric] (16 organs from '
          'radiotherapy contours of children). Labels were mapped onto the 117 TotalSegmentator structures, kidneys '
          'were split into sides by the position of each connected component, and contours without a counterpart '
          '(for example bones and skin) were left unlabelled. The external datasets were resampled to 1.5 mm '
          'isotropic voxels in a common orientation and split 70/10/20 per dataset with a fixed seed, one scan per '
          'patient. The test set contained 40 scans per dataset (160 scans; one paediatric scan had no labelled '
          'structure, leaving 159 patients), and each scan was scored only on the structures its own dataset labels.'),
    ('h2', '4.3 Compared methods'),
    ('p', 'All methods share the backbone, the prompt mix, the presence head, the training budget and the automatic '
          'inference of Sect. 3.6; only the federated mechanism differs. *Centralised* trains on the pooled data, each '
          'scan with its own site’s labels. *Local only* trains one model per site and scores each patient with its own '
          'site’s model. *FedAvg* [@mcmahan2017] is FedMed-LoRA [@fedmedlora] with class tokens and the loss restricted '
          'to annotated structures; *FedProx* adds a proximal term with μ = 0.01 [@li2020fedprox]. *FedAvg-naive* '
          'trains unannotated structures as absent, which exposes the label conflict. *Label-aware averaging* is '
          'component C2 without reweighting (in the spirit of Fed-MENU [@xu2023fedmenu]), and *distillation* is C3 '
          'alone (in the spirit of ConDistFL [@wang2023condistfl]). *FFA-LoRA* freezes the input-side LoRA factor '
          '[@sun2024ffa]; *FedSA-LoRA* keeps the output-side factor local [@guo2025fedsa]; *IAT* splits the factors by '
          'module and adds its orthogonality regulariser [@zhao2026iat]; the last two are personalised and score each '
          'patient with its site’s model. *FedCLASP without reweighting* removes the 1/$π_{c}$ weights. As fully '
          'supervised 3D references, we report nnU-Net v2 (residual encoder M, 1,000 epochs) [@isensee2021; '
          '@isensee2024] trained centrally on the S-A training split with all labels and the released TotalSegmentator '
          'model [@wasserthal2023], neither of which saw a test scan.'),
    ('h2', '4.4 Implementation'),
    ('p', 'Axial slices were rendered with three CT windows (soft tissue, lung and bone) as SAM’s three input channels '
          'at 1,024 × 1,024 pixels. Each training step used one slice with up to 16 prompts; slices were drawn eight '
          'at a time from each loaded scan. All '
          'methods trained for 20,000 steps with AdamW (learning rate 10⁻⁴, weight decay 0.01, gradient clipping 1, '
          'mixed precision), and the final model was evaluated. Federated sites trained 100 local steps per round, which '
          'gave 67 rounds in S-A and 50 in S-B. The trainable model had 2.23 million parameters (about 2.4% of SAM), '
          'so each site sent 8.9 MB per round and direction. Training ran on NVIDIA T4 GPUs; one federated run took '
          '3.5 h (FedAvg) to 4.6 h (FedCLASP, with distillation). The federation was simulated: all sites ran in one '
          'process, with images never mixed between sites.'),
    ('h2', '4.5 Evaluation and statistics'),
    ('p', 'For patient $i$ with the set $C_{i}$ of structures present in the scan (reference volume > 0), Dice per '
          'patient is'),
    ('eq', 'dice', 5),
    ('p', 'and the primary measure is its mean over test patients. We also report normalised surface Dice at 3 mm '
          '[@nikolov2021], the number of structures predicted although absent (false positives) and present but not '
          'predicted (missed) per scan, and, as prompted references, Dice with tight reference boxes (oracle) and with '
          'one 3D box per structure. The primary endpoint, fixed before the main runs, was the S-A difference in '
          'automatic Dice per patient between FedCLASP and FedAvg, averaged over three seeds, tested with a two-sided '
          'paired Wilcoxon signed-rank test over the 109 test patients [@wilcoxon1945]; success required p < 0.05 and a '
          'mean gain of at least 0.020. Secondary comparisons use the same test with 95% bootstrap intervals of the '
          'mean difference (1,000 patient resamples) and Holm correction within each table [@holm1979]. Following '
          'recent recommendations [@maierhein2024], we report all three seeds of every method and all results '
          'regardless of their direction.'),

    ('h1', '5 Results'),
    ('h2', '5.1 Primary endpoint: S-A'),
    ('p', 'Table 2 lists all methods. FedCLASP reached an automatic Dice per patient of {T:sa_fedclasp}, compared with '
          '{T:sa_fedavg} for FedAvg. The paired difference was 0.034 (95% CI 0.028 to 0.040; Holm-adjusted p = 3.5 × '
          '10⁻¹⁵), so the primary endpoint was met. FedCLASP also outperformed every other federated method (Fig. 2a), '
          'including label-aware averaging (+0.009), distillation (+0.010) and federated LoRA variants (+0.095 to '
          '+0.125), and was 0.029 above local training. Centralised training remained 0.113 higher.'),
    ('table', 'sa_main'),
    ('fig', 'fig2_forest', 'full',
     '**Fig. 2** Paired differences in automatic Dice per patient between FedCLASP and each comparator, with 95% '
     'bootstrap intervals (blue: FedCLASP better; red: worse). **a** Scenario S-A, 109 test patients, seeds averaged. '
     '**b** Scenario S-B, 159 test patients; FedCLASP without reweighting has two seeds.'),
    ('h2', '5.2 Transfer between partially labelled sites'),
    ('p', 'The partial-label setting is visible when each patient is scored separately on the structures that its own '
          'site annotates and on those annotated only elsewhere (Fig. 3). Local models cannot segment structures their '
          'site never labelled (Dice 0.000), and the personalised methods FedSA-LoRA and IAT, which keep part of each '
          'model local, reached only 0.015 and 0.055 there despite good scores on their own structures. FedCLASP '
          'reached 0.278 on structures annotated only at other sites, 0.052 more than FedAvg (95% CI 0.043 to 0.061; '
          'Holm-adjusted p < 10⁻¹³, 96 patients with such structures), the highest score of any federated method. '
          'FedAvg-naive, which teaches unannotated structures as absent, collapsed to 0.084 and missed 41 structures '
          'per scan.'),
    ('fig', 'fig3_partial_labels', 'col',
     '**Fig. 3** Scenario S-A: automatic Dice per patient on structures annotated at the patient’s own site (blue) and '
     'on structures annotated only at other sites (orange), mean and SD over three seeds.'),
    ('h2', '5.3 Components'),
    ('p', 'Each component helped on its own in S-A: label-aware averaging raised automatic Dice from 0.271 to 0.296 and '
          'distillation to 0.295. Together without reweighting they reached 0.298, and the reweighting added a small but '
          'significant 0.007 (95% CI 0.002 to 0.011; Holm-adjusted p = 0.003). With prompts, all federated methods were '
          'close: oracle-box Dice was 0.833 to 0.835 for FedAvg, the partial-label variants and FedCLASP, compared with '
          '0.847 for centralised training, so the federated mechanisms mainly changed how well the model finds '
          'structures by itself, not how well it delineates them once found.'),
    ('h2', '5.4 Scenario S-B'),
    ('p', 'Table 3 and Fig. 4 show the federation of four datasets. The order of the methods reversed. FedCLASP reached '
          '{T:sb_fedclasp}, 0.052 below FedAvg ({T:sb_fedavg}; 95% CI −0.058 to −0.046; Holm-adjusted p < 10⁻²⁵). It was '
          'lower at every dataset: by 0.075 on KiTS23, 0.068 on Pediatric-CT-SEG, 0.051 on AMOS and 0.013 on '
          'TotalSegmentator. Label-aware averaging ({T:sb_menu}) and distillation ({T:sb_condist}) alone matched FedAvg. '
          'Removing the reweighting raised FedCLASP by 0.026 (95% CI 0.021 to 0.033), which recovers half of the gap, '
          'but the combination of the two remaining components was still 0.025 below FedAvg. All federated methods '
          'were far below per-site training ({T:sb_local}) and centralised training ({T:sb_central}); FedAvg lost 0.170 '
          'against per-site models. Oracle-box Dice was again similar for all methods (0.820 to 0.853).'),
    ('table', 'sb_main'),
    ('fig', 'fig4_sb_sites', 'col',
     '**Fig. 4** Scenario S-B: automatic Dice per patient by dataset (40 test scans each; mean and SD over seeds; '
     'FedCLASP without reweighting: two seeds).'),
    ('h2', '5.5 Fully supervised references'),
    ('p', 'A 3D nnU-Net trained centrally with all labels on the S-A training split reached 0.865 Dice per patient on '
          'the same 109 test scans, and the released TotalSegmentator model 0.885. Even centralised training of our '
          'promptable backbone in automatic mode (0.418) stayed far below these task-specific networks.'),

    ('h1', '6 Discussion'),
    ('p', 'Within one cohort, the mechanisms of FedCLASP did what the analysis predicts. Averaging class tokens only '
          'over annotating sites removes the dilution of Proposition 1, distillation passes knowledge of a structure '
          'from the sites that label it to the sites that do not, and the combination transferred most where transfer '
          'is needed: on structures that a patient’s site never annotated. Personalised federated LoRA methods, which '
          'were designed for shifts between sites with the same task, did the opposite: by keeping part of the model '
          'local they lost almost all ability to segment structures learned elsewhere. Under partial labels, '
          'personalisation and knowledge transfer pull in different directions.'),
    ('p', 'Across datasets, the same mechanisms failed, and the per-dataset pattern suggests why. In S-B, 97 of the 117 '
          'structures are labelled only by the TotalSegmentator site, while the organs labelled by AMOS, KiTS23 and '
          'Pediatric-CT-SEG are also labelled there. Inverse-share weights therefore emphasise TotalSegmentator-only '
          'structures and de-emphasise exactly the shared organs on which the three external sites are scored, and '
          'FedCLASP lost most at those sites and least at TotalSegmentator. More fundamentally, the assumption of '
          'Proposition 2, an equal expected gradient at all annotating sites, does not hold when sites differ in '
          'population, scanner and preprocessing: a kidney in a contrast-enhanced KiTS23 scan and a kidney in a '
          'paediatric scan do not produce the same gradient. A teacher that is uncertain under such shift may also '
          'distil wrong positives. That per-site models beat every federated method by 0.17 to 0.22 in S-B, with small '
          'label sets and distinct imaging, indicates that domain shift, not missing labels, dominated this federation.'),
    ('p', 'The largest gap in this study is not between federated methods but between automatic and prompted use. With '
          'a tight box, every federated variant delineated structures with Dice above 0.82; in automatic mode the best '
          'reached 0.31 in S-A, and centralised training 0.42, against 0.87 for nnU-Net. Errors were dominated by '
          'missed structures (about 11 per scan for FedCLASP) and by structures whose identity depends on long-range '
          'context, such as individual ribs and vertebrae, which a 2D slice-wise model cannot resolve reliably. For '
          'automatic whole-body segmentation, a promptable 2D foundation model adapted with about 2% of its parameters '
          'is not competitive with task-specific 3D networks; its strengths remain interactive and prompted use, where '
          'federation cost almost nothing (oracle Dice within 0.015 of centralised training).'),
    ('p', 'For practice, our results suggest three recommendations. First, partial-label mechanisms are worth using '
          'when sites share a population and imaging protocol but split the annotation work. Second, annotation-frequency '
          'reweighting should not be applied to heterogeneous federations without checking its assumption, for example '
          'by comparing class gradients between sites. Third, federated studies should evaluate on structures that a '
          'site never annotated and in automatic mode, because reference-derived prompts hide most of the differences '
          'between methods.'),
    ('h2', '6.1 Limitations'),
    ('p', 'The federation was simulated on public data, and exchanging adapters and tokens is not a formal privacy '
          'guarantee. We studied one backbone (SAM ViT-B) with 2D slice-wise inference and a training budget of 20,000 '
          'steps set by the available T4 GPUs; longer training or a 3D localiser may change the absolute numbers. S-A '
          'used one clinical protocol, and its paediatric site had only 20 children in the test set. In S-B, external '
          'datasets were resampled to 1.5 mm and their labels mapped onto TotalSegmentator definitions, which may differ '
          'in how structures are delineated. The S-B ablation without reweighting has two of three seeds at the time of '
          'writing. Finally, three seeds capture training variability but not the variability of site composition.'),

    ('h1', '7 Conclusion'),
    ('p', 'FedCLASP adapts a segmentation foundation model across sites that annotate different structures, without a '
          'human prompt at deployment. Within one cohort, label-aware class tokens and distillation improved automatic '
          'segmentation over federated averaging and transferred knowledge to structures a site never labelled; across '
          'four heterogeneous datasets they did not, and annotation-frequency reweighting was harmful. Automatic '
          'prompting, rather than federation, is the main obstacle to using promptable foundation models for '
          'whole-body CT segmentation.'),
]

DECLARATIONS = [
    ('Funding', '[To be completed by the authors.]'),
    ('Competing interests', 'The authors declare no competing interests. [Confirm.]'),
    ('Ethics approval', 'This study used only public, de-identified datasets released for research; no new patient data '
                        'were collected, and ethics approval was therefore not required. [Confirm with the institution.]'),
    ('Data availability', 'TotalSegmentator v3 (CC BY 4.0), AMOS (CC BY 4.0), KiTS23 (CC BY-NC-SA 4.0) and Pediatric-CT-SEG '
                          '(CC BY 4.0) are publicly available from their providers [@tsv3; @ji2022amos; @heller2023kits; '
                          '@jordan2022pediatric]. Split files, label maps and site definitions are available from the '
                          'authors and will be released with the code.'),
    ('Code availability', 'The code, configuration files and scripts that produce every table and figure will be made '
                          'available at [repository URL] upon publication.'),
    ('Author contributions', '[To be completed, e.g. following the CRediT taxonomy.]'),
]

APPENDIX = [
    ('h1', 'Appendix A Proofs'),
    ('p', '**Proposition 1.** Let site $k$ return $t_{c}$ + $Δ_{c}^{(k)}$, where $Δ_{c}^{(k)}$ = 0 if $c$ ∉ $L_{k}$ '
          'because the token receives no gradient there. FedAvg returns $t_{c}$ + Σ$_{k}$ $p_{k}$ $Δ_{c}^{(k)}$ = '
          '$t_{c}$ + $π_{c}$ $Δ̄_{c}$ with $Δ̄_{c}$ = Σ$_{k:c∈L_{k}}$ $p_{k}$ $Δ_{c}^{(k)}$ / $π_{c}$, the '
          'share-weighted mean update of the annotating sites. Eq. (3) returns $t_{c}$ + $Δ̄_{c}$. ∎'),
    ('p', '**Proposition 2.** Site $k$ minimises Σ$_{c∈L_{k}}$ $w_{c}$ E$_{k}$[ℓ$_{c}$], whose expected gradient is '
          'Σ$_{c∈L_{k}}$ $w_{c}$ $g_{c}$ under the assumption. The sample-weighted aggregate is Σ$_{k}$ $p_{k}$ '
          'Σ$_{c∈L_{k}}$ $w_{c}$ $g_{c}$ = Σ$_{c}$ $w_{c}$ $g_{c}$ Σ$_{k:c∈L_{k}}$ $p_{k}$ = Σ$_{c}$ $π_{c}$ $w_{c}$ '
          '$g_{c}$, which equals Σ$_{c}$ $g_{c}$ for $w_{c}$ = 1/$π_{c}$. Normalising the weights by a constant does not '
          'change the direction of the update. ∎'),
]

REFS = {
    'isensee2021': 'Isensee, F., Jaeger, P.F., Kohl, S.A.A., Petersen, J., Maier-Hein, K.H.: nnU-Net: a self-configuring method '
                   'for deep learning-based biomedical image segmentation. Nat. Methods 18(2), 203–211 (2021)',
    'wasserthal2023': 'Wasserthal, J., Breit, H.-C., Meyer, M.T., Pradella, M., Hinck, D., Sauter, A.W., Heye, T., Boll, D.T., '
                      'Cyriac, J., Yang, S., Bach, M., Segeroth, M.: TotalSegmentator: robust segmentation of 104 anatomic '
                      'structures in CT images. Radiol. Artif. Intell. 5(5), e230024 (2023)',
    'mcmahan2017': 'McMahan, B., Moore, E., Ramage, D., Hampson, S., Agüera y Arcas, B.: Communication-efficient learning of deep '
                   'networks from decentralized data. In: Proc. AISTATS, PMLR 54, pp. 1273–1282 (2017)',
    'rieke2020': 'Rieke, N., Hancox, J., Li, W., et al.: The future of digital health with federated learning. NPJ Digit. Med. '
                 '3, 119 (2020)',
    'sheller2020': 'Sheller, M.J., Edwards, B., Reina, G.A., et al.: Federated learning in medicine: facilitating '
                   'multi-institutional collaborations without sharing patient data. Sci. Rep. 10, 12598 (2020)',
    'kaissis2020': 'Kaissis, G.A., Makowski, M.R., Rückert, D., Braren, R.F.: Secure, privacy-preserving and federated machine '
                   'learning in medical imaging. Nat. Mach. Intell. 2(6), 305–311 (2020)',
    'kirillov2023': 'Kirillov, A., Mintun, E., Ravi, N., et al.: Segment anything. In: Proc. IEEE/CVF Int. Conf. Comput. Vis. '
                    '(ICCV), pp. 4015–4026 (2023)',
    'ma2024medsam': 'Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B.: Segment anything in medical images. Nat. Commun. 15, 654 '
                    '(2024)',
    'hu2022lora': 'Hu, E.J., Shen, Y., Wallis, P., et al.: LoRA: low-rank adaptation of large language models. In: Proc. Int. '
                  'Conf. Learn. Represent. (ICLR) (2022)',
    'sun2024ffa': 'Sun, Y., Li, Z., Li, Y., Ding, B.: Improving LoRA in privacy-preserving federated learning. In: Proc. Int. '
                  'Conf. Learn. Represent. (ICLR) (2024)',
    'guo2025fedsa': 'Guo, P., Zeng, S., Wang, Y., Fan, H., Wang, F., Qu, L.: Selective aggregation for low-rank adaptation in '
                    'federated learning. In: Proc. Int. Conf. Learn. Represent. (ICLR) (2025)',
    'zhao2026iat': 'Zhao, et al.: Shift-dependent asymmetry: orthogonal inverse LoRA for federated fine-tuning (IAT). In: Proc. '
                   'Int. Conf. Mach. Learn. (ICML) (2026). arXiv:2606.08687 [verify]',
    'fedmedlora': 'Zhou, et al.: FedMed-LoRA [full title to be verified]. Complex Intell. Syst. (2026). '
                  'https://doi.org/10.1007/s40747-026-02548-1',
    'fedfms2024': 'Liu, Y., et al.: FedFMS: exploring federated foundation models for medical image segmentation. In: Proc. '
                  'MICCAI (2024). arXiv:2403.05408 [verify]',
    'xu2023fedmenu': 'Xu, X., Deng, H.H., Gateno, J., Yan, P.: Federated multi-organ segmentation with inconsistent labels. '
                     'IEEE Trans. Med. Imaging 42(10), 2948–2960 (2023)',
    'wang2023condistfl': 'Wang, P., Shen, C., Wang, W., Oda, M., Fuh, C.-S., Mori, K., Roth, H.R.: ConDistFL: conditional '
                         'distillation for federated learning from partially annotated data. In: MICCAI Workshops, LNCS '
                         '14293 (2023)',
    'zhang2021dodnet': 'Zhang, J., Xie, Y., Xia, Y., Shen, C.: DoDNet: learning to segment multi-organ and tumors from multiple '
                       'partially labeled datasets. In: Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), pp. '
                       '1195–1204 (2021)',
    'shi2021marginal': 'Shi, G., Xiao, L., Chen, Y., Zhou, S.K.: Marginal loss and exclusion loss for partially supervised '
                       'multi-organ segmentation. Med. Image Anal. 70, 101979 (2021)',
    'wan2024fediod': 'Wan, et al.: FedIOD: federated multi-organ segmentation from partial labels by exploring inter-organ '
                     'dependency. IEEE J. Biomed. Health Inform. (2024). https://doi.org/10.1109/JBHI.2024.3381844 [verify]',
    'kim2024': 'Kim, et al.: [title to be verified]. Med. Image Anal. (2024). https://doi.org/10.1016/j.media.2024.103156',
    'ulrich2023multitalent': 'Ulrich, C., Isensee, F., Wald, T., Zenk, M., Baumgartner, M., Maier-Hein, K.H.: MultiTalent: a '
                             'multi-dataset approach to medical image segmentation. In: Proc. MICCAI, LNCS 14222 (2023)',
    'liu2023universal': 'Liu, J., Zhang, Y., Chen, J.-N., et al.: CLIP-driven universal model for organ segmentation and tumor '
                        'detection. In: Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), pp. 21152–21164 (2023)',
    'zhao2025sat': 'Zhao, Z., et al.: One model to rule them all: towards universal segmentation for medical images with text '
                   'prompts (SAT). NPJ Digit. Med. (2025). https://doi.org/10.1038/s41746-025-01964-w [verify]',
    'he2025vista3d': 'He, Y., et al.: VISTA3D: a unified segmentation foundation model for 3D medical imaging. In: Proc. '
                     'IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR) (2025). arXiv:2406.05285',
    'lin2025samct': 'Lin, X., et al.: SAMCT: segment any CT allowing labor-free task-indicator prompts. IEEE Trans. Med. '
                    'Imaging (2025). arXiv:2403.13258 [verify]',
    'xie2025masksam': 'Xie, B., et al.: MaskSAM: towards auto-prompt SAM with mask classification for volumetric medical image '
                      'segmentation. arXiv:2403.14103 (2024) [verify venue]',
    'carion2020detr': 'Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S.: End-to-end object '
                      'detection with transformers. In: Proc. Eur. Conf. Comput. Vis. (ECCV), LNCS 12346, pp. 213–229 (2020)',
    'cheng2021maskformer': 'Cheng, B., Schwing, A.G., Kirillov, A.: Per-pixel classification is not all you need for semantic '
                           'segmentation. In: Adv. Neural Inf. Process. Syst. (NeurIPS) 34, pp. 17864–17875 (2021)',
    'ravi2024sam2': 'Ravi, N., Gabeur, V., Hu, Y.-T., et al.: SAM 2: segment anything in images and videos. arXiv:2408.00714 '
                    '(2024)',
    'tsv3': 'Wasserthal, J., et al.: TotalSegmentator CT dataset, version 3. Zenodo (2026). '
            'https://doi.org/10.5281/zenodo.22688904 [verify]',
    'ji2022amos': 'Ji, Y., Bai, H., Ge, C., et al.: AMOS: a large-scale abdominal multi-organ benchmark for versatile medical '
                  'image segmentation. In: Adv. Neural Inf. Process. Syst. (NeurIPS) 35, Datasets and Benchmarks Track (2022)',
    'heller2023kits': 'Heller, N., et al.: The KiTS23 challenge: kidney and kidney tumor segmentation. '
                      'https://kits-challenge.org/kits23/ (2023)',
    'jordan2022pediatric': 'Jordan, P., Adamson, P.M., Bhattbhatt, V., et al.: Pediatric chest–abdomen–pelvis and '
                           'abdomen–pelvis CT images with expert organ contours. Med. Phys. 49(5), 3523–3528 (2022)',
    'li2020fedprox': 'Li, T., Sahu, A.K., Zaheer, M., Sanjabi, M., Talwalkar, A., Smith, V.: Federated optimization in '
                     'heterogeneous networks. In: Proc. Mach. Learn. Syst. (MLSys) 2, pp. 429–450 (2020)',
    'isensee2024': 'Isensee, F., Wald, T., Ulrich, C., et al.: nnU-Net revisited: a call for rigorous validation in 3D medical '
                   'image segmentation. In: Proc. MICCAI, LNCS 15009, pp. 488–498 (2024)',
    'nikolov2021': 'Nikolov, S., Blackwell, S., Zverovitch, A., et al.: Clinically applicable segmentation of head and neck '
                   'anatomy for radiotherapy: deep learning algorithm development and validation study. J. Med. Internet '
                   'Res. 23(7), e26151 (2021)',
    'wilcoxon1945': 'Wilcoxon, F.: Individual comparisons by ranking methods. Biom. Bull. 1(6), 80–83 (1945)',
    'holm1979': 'Holm, S.: A simple sequentially rejective multiple test procedure. Scand. J. Stat. 6(2), 65–70 (1979)',
    'maierhein2024': 'Maier-Hein, L., Reinke, A., Godau, P., et al.: Metrics reloaded: recommendations for image analysis '
                     'validation. Nat. Methods 21(2), 195–212 (2024)',
}
