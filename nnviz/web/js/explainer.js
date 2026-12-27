/**
 * nnviz — Plain-English Beginner Explainer Dictionary & Helpers
 *
 * Every entry uses warm, everyday language so a curious newcomer who has never
 * trained a neural network can immediately understand what each layer, signal,
 * button, and chart is doing. Optional math formulas are provided separately so
 * they stay hidden unless the user toggles "Show Math".
 */

import { formatParamCount, formatSci, formatShape } from "./protocol.js";

/**
 * Universal dictionary mapping key -> { title, category, what, why, formula? }
 */
export const EXPLAINER = {
  // ── Operations (Layers) ────────────────────────────────────────────────────
  op_input: {
    title: "Input Data",
    category: "Layer",
    what: "The starting point where raw data—like a handwritten digit image—enters the network as a grid of numbers.",
    why: "Computers cannot see pictures directly. Turning brightness into numbers gives every later layer something to measure.",
    formula: "x ∈ [0, 1]^(C×H×W)",
  },
  op_standardize: {
    title: "Standardize Input",
    category: "Layer",
    what: "Shifts and scales incoming numbers so they sit comfortably around zero with a steady spread.",
    why: "When brightness numbers are centered and balanced, the network learns faster and avoids lopsided first steps.",
    formula: "x' = (x − μ) / σ",
  },
  op_flatten: {
    title: "Flatten to a List",
    category: "Layer",
    what: "Unrolls a 2D image or stack of pattern maps into one long single-file row of numbers.",
    why: "Decision layers near the end expect a simple list of clues rather than a grid, so this bridges the two shapes.",
    formula: "[C, H, W] → [C·H·W]",
  },
  op_linear: {
    title: "Fully Connected Layer",
    category: "Layer",
    what: "Every neuron looks at every input clue, multiplies each by its own learned importance score (weight), and adds them up.",
    why: "This lets the network mix clues from across the whole input to spot high-level combinations like loops or tall stems.",
    formula: "y = Wx + b",
  },
  op_conv2d: {
    title: "Pattern Scanner (Conv2D)",
    category: "Layer",
    what: "Slides small magnifying filters across an image to spot local patterns like straight edges, curves, and corners.",
    why: "Reusing the same tiny filter everywhere lets the network recognize a stroke no matter where it sits in the drawing.",
    formula: "y[i,j] = Σ x[i+m,j+n]·k[m,n] + b",
  },
  op_batchnorm1d: {
    title: "Balance Numbers (BatchNorm)",
    category: "Layer",
    what: "Recalibrates each feature across a mini-batch so values stay centered around zero and reasonably sized.",
    why: "Keeps signals from drifting too huge or shrinking too tiny between layers, making training much steadier.",
    formula: "y = γ·(x − μ)/√(σ² + ε) + β",
  },
  op_batchnorm2d: {
    title: "Balance Feature Maps (BatchNorm2D)",
    category: "Layer",
    what: "Normalizes each pattern map across the batch so no single detector shouts over all the others.",
    why: "Smooths the learning landscape so the network can use bigger learning steps safely and settle faster.",
    formula: "y_c = γ_c·(x_c − μ_c)/√(σ_c² + ε) + β_c",
  },
  op_relu: {
    title: "ReLU Switch",
    category: "Activation",
    what: "Turns off any negative number by setting it to zero while letting positive numbers pass straight through unchanged.",
    why: "Adds simple yes/no bends so the network can learn curved, real-world rules instead of only straight lines.",
    formula: "f(x) = max(0, x)",
  },
  op_leakyrelu: {
    title: "Leaky ReLU Switch",
    category: "Activation",
    what: "Passes positive numbers as-is, and shrinks negative numbers down to a tiny trickle instead of shutting them off completely.",
    why: "That tiny trickle stops neurons from falling permanently asleep when they receive mostly negative inputs.",
    formula: "f(x) = x if x > 0 else αx",
  },
  op_gelu: {
    title: "GELU Smooth Switch",
    category: "Activation",
    what: "A gentle, curved gate that smoothly dials down small or negative numbers instead of clipping them sharply at zero.",
    why: "Its smooth curve helps learning signals flow more naturally near zero, often leading to steadier fine-tuning.",
    formula: "f(x) = x · Φ(x)",
  },
  op_sigmoid: {
    title: "Sigmoid Dial (0 to 1)",
    category: "Activation",
    what: "Squashes any number—no matter how huge or tiny—onto a smooth scale between 0 and 1.",
    why: "Handy when you want a score to read like a percentage or a soft valve controlling how much signal gets through.",
    formula: "σ(x) = 1 / (1 + e^(−x))",
  },
  op_tanh: {
    title: "Tanh Dial (−1 to +1)",
    category: "Activation",
    what: "Squashes any number smoothly into the balanced range between −1 and +1, centered right at zero.",
    why: "Keeping outputs balanced around zero lets neurons express both strong positive support and strong opposition.",
    formula: "tanh(x) = (e^x − e^(−x)) / (e^x + e^(−x))",
  },
  op_maxpool2d: {
    title: "Keep Strongest (MaxPool)",
    category: "Pooling",
    what: "Shrinks the image by looking at small patches (like 2×2 squares) and keeping only the single strongest value from each.",
    why: "Cuts down computation and helps the network stay focused on whether a pattern appeared—not its exact pixel spot.",
    formula: "y = max(window)",
  },
  op_avgpool2d: {
    title: "Blend Patch (AvgPool)",
    category: "Pooling",
    what: "Shrinks the image by taking the average value of each small patch of neighboring numbers.",
    why: "Summarizes the overall presence of a pattern smoothly without letting one noisy pixel dominate the result.",
    formula: "y = mean(window)",
  },
  op_dropout: {
    title: "Random Practice Off (Dropout)",
    category: "Regularizer",
    what: "During training, randomly turns off a fraction of neurons each step so the rest have to pick up the slack.",
    why: "Stops the network from memorizing training examples by forcing it to build redundant, team-based clues.",
    formula: "y = (x ⊙ mask) / (1 − p)",
  },
  op_dropout2d: {
    title: "Drop Whole Maps (Dropout2D)",
    category: "Regularizer",
    what: "During training, randomly silences entire pattern maps at once rather than isolated pixels.",
    why: "Encourages the network to rely on a diverse mix of detectors instead of obsessing over one favorite feature map.",
    formula: "y_c = (x_c · m_c) / (1 − p)",
  },
  op_add: {
    title: "Skip Add (Merge)",
    category: "Merge",
    what: "Adds two signals together element by element—typically combining a fresh layer output with an earlier shortcut.",
    why: "Lets the network learn small improvements on top of what it already knows, and creates a clean highway for feedback.",
    formula: "y = x + F(x)",
  },
  op_concat: {
    title: "Combine Side-by-Side (Concat)",
    category: "Merge",
    what: "Joins clues from parallel branches side by side into one wider stack without throwing any information away.",
    why: "Lets different specialists—like fine-detail and big-picture paths—hand all their findings together to the next layer.",
    formula: "y = [x₁, x₂, …]",
  },
  op_head: {
    title: "Final Answer Scorer",
    category: "Output",
    what: "Turns the final summary clues into one score for each possible answer (such as digits 0 through 9).",
    why: "Whichever answer gets the highest score is the network's best guess—and comparing it to the truth creates the error signal.",
    formula: "p = softmax(z)",
  },
  op_generic: {
    title: "Processing Step",
    category: "Layer",
    what: "Transforms the incoming numbers into a new shape or set of values according to this operation's rule.",
    why: "Each step reshapes or refines the data so the final layer can make a clearer, more confident prediction.",
  },

  // ── Core Concepts & Edges ──────────────────────────────────────────────────
  concept_neuron: {
    title: "Neuron",
    category: "Concept",
    what: "A tiny calculator that takes incoming numbers, weighs how much it trusts each one, adds a bias, and outputs a single score.",
    why: "Thousands of simple neurons working in layers can team up to recognize handwritten digits, speech, or complex patterns.",
    formula: "a = f(Σ wᵢxᵢ + b)",
  },
  concept_weight_pos: {
    title: "Positive Weight (Slate)",
    category: "Weight",
    what: "A slate-blue connection that says: \"When this input is strong, boost the next neuron's score.\"",
    why: "Thicker slate lines mean stronger \"yes, that supports my answer\" votes learned during training.",
    formula: "w > 0",
  },
  concept_weight_neg: {
    title: "Negative Weight (Vermilion)",
    category: "Weight",
    what: "A vermilion-red connection that says: \"When this input is strong, push the next neuron's score down.\"",
    why: "Negative votes help rule out wrong answers—for example, a closed loop argues against the digit 1.",
    formula: "w < 0",
  },
  concept_bias: {
    title: "Bias (Starting Offset)",
    category: "Parameter",
    what: "A neuron's built-in head start—a steady number added before deciding whether to fire.",
    why: "Lets a neuron stay quiet until evidence is strong enough, or stay active by default even when inputs are zero.",
    formula: "z = Wx + b",
  },
  concept_activation: {
    title: "Activation (Signal Strength)",
    category: "Signal",
    what: "The actual number a neuron outputs after looking at the current example—shown in warm ochre.",
    why: "Bright activations tell you which neurons woke up and reacted strongly to what the network just saw.",
    formula: "a = f(z)",
  },
  concept_dead_relu: {
    title: "Asleep (Dead) Neurons",
    category: "Health",
    what: "The share of ReLU neurons that output exactly 0 for every example—essentially switched off.",
    why: "A few quiet neurons are normal and selective, but if most fall asleep the layer stops learning useful patterns.",
    formula: "dead% = P(a = 0) × 100",
  },
  concept_gradient: {
    title: "Learning Signal (Gradient)",
    category: "Training",
    what: "A feedback arrow sent backward from the mistake telling each weight which way—and how much—to change.",
    why: "Tiny gradients mean learning has stalled; huge gradients can make updates wild; steady ones produce smooth progress.",
    formula: "g = ∂L / ∂w",
  },
  concept_loss: {
    title: "Error Score (Loss)",
    category: "Training",
    what: "A single grade measuring how wrong the network's guesses were on the latest batch of examples.",
    why: "Lower is better! Training is just the process of nudging weights step by step to drive this error score down.",
    formula: "L = −log p(y_true)",
  },
  concept_accuracy: {
    title: "Accuracy",
    category: "Training",
    what: "The percentage of examples where the network's top-scoring guess matched the true answer.",
    why: "Easy to read like a test score: going from 10% (random guessing on digits) toward 98% shows real learning.",
    formula: "acc = correct / total",
  },
  concept_lr: {
    title: "Step Size (Learning Rate)",
    category: "Optimizer",
    what: "Controls how big of a nudge each weight receives on every training update.",
    why: "Too big and the network overshoots the answer; too small and training crawls at a snail's pace.",
    formula: "w ← w − η · Δw",
  },
  concept_adam_m: {
    title: "Momentum Memory (Adam m)",
    category: "Optimizer",
    what: "A running average of recent learning signals that acts like rolling momentum downhill.",
    why: "Helps the network keep cruising steadily through flat areas instead of zig-zagging on every noisy batch.",
    formula: "mₜ = β₁mₜ₋₁ + (1−β₁)gₜ",
  },
  concept_adam_v: {
    title: "Roughness Tracker (Adam v)",
    category: "Optimizer",
    what: "Tracks how bumpy or large recent gradients have been for each individual weight.",
    why: "Automatically shrinks steps on jittery weights and boosts steps on gentle ones for smoother learning.",
    formula: "vₜ = β₂vₜ₋₁ + (1−β₂)gₜ²",
  },
  concept_update_ratio: {
    title: "Relative Nudge Size (Δw / w)",
    category: "Optimizer",
    what: "Compares how big the latest weight update was to the size of the weight itself.",
    why: "Healthy training usually nudges weights by roughly 0.01% to 1% per step—big enough to learn, small enough to stay stable.",
    formula: "ratio = ‖Δw‖ / ‖w‖",
  },
  edge_flow: {
    title: "Forward Signal Wire",
    category: "Connection",
    what: "Carries numbers straight from one layer into the next during a prediction, and feedback back during learning.",
    why: "Think of it as the main assembly line passing refined clues down the network.",
  },
  edge_skip: {
    title: "Shortcut Wire (Skip)",
    category: "Connection",
    what: "A shortcut wire letting signals & learning jump ahead over intermediate layers without getting altered.",
    why: "Protects early clues and lets learning feedback reach early layers cleanly even in deep networks.",
    formula: "y = x + F(x)",
  },
  edge_concat: {
    title: "Parallel Join (Concat)",
    category: "Connection",
    what: "Merges parallel paths side-by-side so the next layer sees every branch's clues together.",
    why: "Preserves distinct viewpoints—like narrow and wide pattern scanners—without blending them prematurely.",
    formula: "[a, b]",
  },
  edge_branch: {
    title: "Split Path (Branch)",
    category: "Connection",
    what: "Splits work across parallel paths so the same data can be inspected in different ways at the same time.",
    why: "One path can look at fine local detail while another takes a broader view before merging back together.",
  },

  // ── Top Header & Canvas UI Controls ────────────────────────────────────────
  ui_run_select: {
    title: "Choose a Recording",
    category: "Control",
    what: "Switches between saved training runs—like comparing a simple MLP with a pattern-scanning CNN.",
    why: "Different architectures solve the same problem in completely different ways. Explore and compare them side by side.",
  },
  ui_status: {
    title: "Connection Status",
    category: "Status",
    what: "Shows whether you are watching a live training run streaming in real time or browsing a saved replay.",
    why: "When it reads LIVE, new training steps appear automatically as soon as the model computes them.",
  },
  ui_tab_graph: {
    title: "Network Blueprint",
    category: "View",
    what: "Shows the full map of layers connected left-to-right from raw input to final answer (shortcut: 1).",
    why: "The best place to see how clues flow forward and how learning signals ripple back through the model.",
  },
  ui_tab_features: {
    title: "Pattern Gallery",
    category: "View",
    what: "Displays the tiny visual filters and activation maps each layer produces as miniature images (shortcut: 2).",
    why: "Makes abstract math tangible—you can literally watch early edge detectors turn into high-level shapes.",
  },
  ui_tab_optimizer: {
    title: "Training Health",
    category: "View",
    what: "Plots error score, accuracy, step size, gradient strength, and asleep neurons across training (shortcut: 3).",
    why: "Helps you spot at a glance whether the network is learning smoothly, stalling, or struggling.",
  },
  ui_tab_probe: {
    title: "Test Your Own Drawing",
    category: "View",
    what: "Lets you sketch a digit or upload an image and watch this exact checkpoint guess it live (shortcut: 4).",
    why: "Testing with your own hand turns a static diagram into an interactive experiment.",
  },
  ui_flow_both: {
    title: "Show Both Directions",
    category: "Flow",
    what: "Animates forward predictions (left → right) and backward learning feedback (right → left) together.",
    why: "Lets you see the complete training loop in action—guess, check, and learn.",
  },
  ui_flow_forward: {
    title: "Forward Pass Only",
    category: "Flow",
    what: "Highlights only the forward path carrying input numbers toward the final guess.",
    why: "Great when you want to focus cleanly on how the model reads an example without extra visual clutter.",
  },
  ui_flow_gradients: {
    title: "Learning Signals Only",
    category: "Flow",
    what: "Highlights only the backward vermilion feedback flowing from the mistake back to every layer.",
    why: "Shows which layers are receiving the strongest nudge to improve on this training step.",
  },
  ui_zoom_in: {
    title: "Zoom In",
    category: "Navigation",
    what: "Moves closer to the blueprint so layers reveal finer details—like neurons, weights, and exact numbers.",
    why: "Zooming smoothly shifts from the big-picture map to individual connections inside a layer.",
  },
  ui_zoom_out: {
    title: "Zoom Out",
    category: "Navigation",
    what: "Pulls back to show more of the network at once in a simpler, high-level overview.",
    why: "Helpful for seeing how parallel branches and shortcut wires connect across the whole model.",
  },
  ui_zoom_fit: {
    title: "Fit Whole Network",
    category: "Navigation",
    what: "Automatically centers and scales the diagram so every layer fits comfortably inside the window (shortcut: F).",
    why: "One click gets you back to the full blueprint if you ever pan off to the side.",
  },
  ui_toggle_inspector: {
    title: "Layer Inspector Panel",
    category: "Layout",
    what: "Opens or hides the side sheet containing histograms, curves, and exact stats for the selected layer (shortcut: I).",
    why: "Keep it open while digging into a layer's behavior, or collapse it for maximum canvas breathing room.",
  },
  ui_tour_btn: {
    title: "Guided Walkthrough",
    category: "Learn",
    what: "Launches a step-by-step animated story walking through one forward guess, the error check, and learning update.",
    why: "The fastest, friendliest way to understand how a neural network actually learns from start to finish.",
  },
  ui_math_toggle: {
    title: "Show Math Formulas",
    category: "Preference",
    what: "Turns compact mathematical formulas on or off inside tooltips, animations, and the walkthrough.",
    why: "Keep it off for pure plain English, or flip it on whenever you're curious how the underlying equation is written.",
  },
  ui_neuron_slider: {
    title: "Neuron Detail Density",
    category: "Display",
    what: "Controls how many sample neurons and connection lines are drawn inside each layer card.",
    why: "Lower counts keep the picture ultra-clean; higher counts reveal richer patterns across the layer.",
  },
  ui_legend_slate: {
    title: "Slate Blue — Weights (+)",
    category: "Legend",
    what: "Marks positive learned weights—connections that push the next neuron's score upward.",
    why: "Consistent color coding lets you scan the whole canvas and immediately tell which values are parameters.",
  },
  ui_legend_vermilion: {
    title: "Vermilion — Learning / (−)",
    category: "Legend",
    what: "Marks learning signals (gradients), negative weights, errors, and asleep-neuron warnings.",
    why: "Any vermilion pulse or bar draws your eye to where feedback, opposition, or tension is happening.",
  },
  ui_legend_ochre: {
    title: "Ochre — Active Signals",
    category: "Legend",
    what: "Marks neuron outputs (activations)—how strongly each layer reacted to the current input.",
    why: "Bright ochre shows where the network is actively lighting up as data flows forward.",
  },
  ui_legend_sage: {
    title: "Sage Green — Accuracy / Healthy",
    category: "Legend",
    what: "Marks accuracy, winning predictions, and healthy layer indicators.",
    why: "Green signals progress and confirmation—things going right during training or testing.",
  },
  ui_hud_lod: {
    title: "Detail Level",
    category: "Canvas",
    what: "Shows the current zoom detail tier: Overview (macro), Layer Summary (meso), or Inside View (micro).",
    why: "The blueprint automatically simplifies when far away and adds rich internal visuals when you zoom closer.",
  },
  ui_hud_model: {
    title: "Model Summary",
    category: "Canvas",
    what: "Displays the model's name and total count of trainable knobs (parameters).",
    why: "More parameters give a model more capacity to memorize details, though clever structure often wins with fewer.",
  },
  ui_render_mode: {
    title: "Drawing Engine",
    category: "Canvas",
    what: "Indicates whether heatmaps are being accelerated by your GPU (WebGL2) or drawn cleanly in software (2D).",
    why: "Both modes show identical data—the fallback ensures the app works smoothly on every computer.",
  },

  // ── Panel Controls ─────────────────────────────────────────────────────────
  panel_timeline_play: {
    title: "Play / Pause Replay",
    category: "Timeline",
    what: "Steps automatically through recorded training checkpoints like flipping through a movie (shortcut: Space).",
    why: "Watching weights and accuracy evolve over time reveals the moment the network \"clicks\" and starts recognizing patterns.",
  },
  panel_timeline_prev: {
    title: "Previous Snapshot",
    category: "Timeline",
    what: "Jumps back one recorded training step (shortcut: ←).",
    why: "Useful for comparing a layer right before and right after a big change in error or accuracy.",
  },
  panel_timeline_next: {
    title: "Next Snapshot",
    category: "Timeline",
    what: "Advances forward one recorded training step (shortcut: →).",
    why: "Step frame-by-frame to watch weights slowly organize from random static into clear filters.",
  },
  panel_timeline_speed: {
    title: "Playback Speed",
    category: "Timeline",
    what: "Adjusts how fast the timeline moves from one training snapshot to the next (0.5× to 8×).",
    why: "Slow down to study subtle shifts, or speed up to skim a long training run in seconds.",
  },
  panel_timeline_live: {
    title: "Follow Live Edge",
    category: "Timeline",
    what: "Locks the view onto the newest incoming snapshot whenever a live training run is streaming.",
    why: "Turn it off anytime to pause and inspect an earlier moment without the timeline jumping away.",
  },
  panel_timeline_scrubber: {
    title: "Training Progress Ruler",
    category: "Timeline",
    what: "Drag or click anywhere along the ruler to jump straight to that moment in training.",
    why: "Shows the vermilion error curve dipping down and sage accuracy climbing up right behind your cursor.",
  },
  panel_inspector_hist_w: {
    title: "Weight Distribution",
    category: "Inspector",
    what: "A bar chart showing how this layer's learned weights are spread between negative (vermilion) and positive (slate).",
    why: "Healthy weights usually form a tidy bell around zero and gently widen as the layer specializes.",
  },
  panel_inspector_hist_g: {
    title: "Gradient Distribution",
    category: "Inspector",
    what: "A bar chart showing the sizes of the learning nudges arriving at this layer on the current step.",
    why: "If everything stacks right at zero, this layer has stopped learning; wide, balanced bars mean active updates.",
  },
  panel_inspector_hist_a: {
    title: "Activation Distribution",
    category: "Inspector",
    what: "A bar chart showing how strongly this layer's neurons fired on the current batch.",
    why: "Helps you verify signals aren't dying out at zero or exploding off the right side of the chart.",
  },
  panel_inspector_act_curve: {
    title: "Activation Response Curve",
    category: "Inspector",
    what: "Plots the layer's switching rule with a shaded band showing where most incoming numbers actually landed.",
    why: "Reveals whether neurons are working in the active curved zone or stuck in a flat region where learning slows.",
  },
  panel_inspector_dead_relu: {
    title: "Asleep Neurons Meter",
    category: "Inspector",
    what: "Measures what fraction of this layer's neurons output exactly zero on the current snapshot.",
    why: "High percentages (especially above 25–40%) warn that large parts of this layer have gone silent.",
  },
  panel_inspector_stats: {
    title: "Summary Numbers",
    category: "Inspector",
    what: "Shows average, spread, smallest, largest, and overall strength for this layer's weights, gradients, and outputs.",
    why: "Gives exact numbers to back up what you see visually in the charts above.",
  },
  panel_inspector_opt: {
    title: "Optimizer Memory (Adam)",
    category: "Inspector",
    what: "Displays Adam's momentum (m), roughness tracker (v), and how large the latest weight nudge was compared to weight size.",
    why: "Tells you how aggressively the trainer is adjusting this specific layer right now.",
  },
  panel_inspector_probe_btn: {
    title: "Test on Your Own Drawing",
    category: "Inspector",
    what: "Jumps straight to the Probe tab so you can draw an image and watch this layer react in real time.",
    why: "Hands-on experiments reveal what a layer actually responds to far better than static statistics alone.",
  },
  panel_features_strip: {
    title: "Layer-by-Layer Strip",
    category: "Features",
    what: "Lines up each layer's miniature filters and activation maps from input on the left to deep clues on the right.",
    why: "Shows how simple pixels gradually assemble into edges, curves, and recognizable object parts.",
  },
  panel_features_channel: {
    title: "Channel Filter",
    category: "Features",
    what: "Limits the gallery to show just one detector channel at a time—or all channels together.",
    why: "Useful for zooming in on a single favorite pattern detector to see what it notices.",
  },
  panel_features_modal: {
    title: "Enlarged Map View",
    category: "Features",
    what: "Click any tiny filter or map tile to open a crisp zoomed-in view with its exact value range.",
    why: "Makes it effortless to inspect individual pixel weights or subtle bright spots.",
  },
  panel_optimizer_loss: {
    title: "Error & Accuracy Over Time",
    category: "Optimizer",
    what: "Plots the network's error score (vermilion) and accuracy (sage) across every recorded snapshot.",
    why: "You want error trending downward and accuracy climbing smoothly toward the top.",
  },
  panel_optimizer_lr: {
    title: "Step Size Schedule",
    category: "Optimizer",
    what: "Shows how the learning rate changed throughout training.",
    why: "Many runs start with confident steps and gradually shrink them near the end to fine-tune accurately.",
  },
  panel_optimizer_grad_bars: {
    title: "Learning Strength by Layer",
    category: "Optimizer",
    what: "Compares how strong the learning feedback is in each layer. Click any bar to jump to that layer.",
    why: "Spots imbalances immediately—like early layers barely receiving any feedback while final layers do all the work.",
  },
  panel_optimizer_dead: {
    title: "Asleep Neurons by Layer",
    category: "Optimizer",
    what: "Shows the percentage of silent (zero-output) ReLU neurons in every activation layer.",
    why: "Helps pinpoint exactly where capacity might be going unused if accuracy plateaus early.",
  },
  panel_optimizer_table: {
    title: "Layer Health Table",
    category: "Optimizer",
    what: "A side-by-side scorecard listing weight size, gradient size, optimizer memory, nudge ratio, and asleep % for every layer.",
    why: "Click any row to inspect that layer's full charts without losing your place in the table.",
  },
  panel_probe_canvas: {
    title: "Drawing Pad",
    category: "Probe",
    what: "Sketch any digit (or pattern) directly onto the 28×28 input grid with your mouse or finger.",
    why: "Try messy, off-center, or tricky digits to see where the network is confident—and where it gets fooled.",
  },
  panel_probe_brush: {
    title: "Brush & Eraser Size",
    category: "Probe",
    what: "Adjusts stroke thickness or switches between drawing bright ink and erasing back to dark background.",
    why: "Thicker strokes match classic bold handwritten digits and often produce much cleaner predictions.",
  },
  panel_probe_clear: {
    title: "Clear Canvas",
    category: "Probe",
    what: "Wipes the drawing pad blank so you can start a fresh sketch.",
    why: "One click resets the input without changing your selected training step.",
  },
  panel_probe_upload: {
    title: "Upload an Image",
    category: "Probe",
    what: "Loads a photo or picture from your computer, converts it to grayscale, and shrinks it to fit the network's input.",
    why: "Lets you test real-world handwriting or shapes without redrawing them by hand.",
  },
  panel_probe_run: {
    title: "Run Prediction",
    category: "Probe",
    what: "Feeds your current drawing through the saved network at this exact timeline step.",
    why: "Compare step 0 (random guesses) with the final step to feel the difference training made.",
  },
  panel_probe_target: {
    title: "Focus Class",
    category: "Probe",
    what: "Chooses which answer (or the model's top guess) the attention heatmap explains.",
    why: "Ask \"Which pixels made you think this looks like a 3?\" versus \"What argues for an 8?\"",
  },
  panel_probe_auto: {
    title: "Auto-Update While Drawing",
    category: "Probe",
    what: "Automatically re-runs the network a moment after each stroke instead of waiting for you to click Run.",
    why: "Makes it feel like the network is reading your mind live as your digit takes shape.",
  },
  panel_probe_probs: {
    title: "Confidence Scores",
    category: "Probe",
    what: "Shows how confident the network is in every possible answer, with its top pick highlighted in sage green.",
    why: "Even when the top guess is right, seeing a close runner-up reveals what else the drawing resembles.",
  },
  panel_probe_cam: {
    title: "Where It Looked (Heatmap)",
    category: "Probe",
    what: "Overlays a warm highlight on the pixels that mattered most for the network's decision.",
    why: "Builds trust by showing whether the model looked at the actual stroke—or got distracted by background noise.",
  },
  io_input_card: {
    title: "Initial Input Example",
    category: "Input",
    what: "Shows the exact handwritten digit entering the network right now as a 28×28 grid of brightness numbers.",
    why: "Seeing a real example makes every layer in the middle feel concrete instead of abstract math.",
  },
  io_output_card: {
    title: "Final Output Prediction",
    category: "Output",
    what: "Shows what the network actually guesses for this exact input at the current training step.",
    why: "Scrub the timeline from early steps to the end to watch its guess sharpen and flip from wrong to right.",
  },
  io_shuffle: {
    title: "Random Example",
    category: "Input",
    what: "Picks a new random handwritten digit from the test dataset and sends it through the network immediately.",
    why: "Testing several different examples shows where the network is strong and where it still gets tricked.",
  },
  io_prev: {
    title: "Previous Example",
    category: "Input",
    what: "Steps backward to the previous handwritten digit in the current list.",
    why: "Handy for comparing tricky look-alike digits side by side (like messy 4s and 9s).",
  },
  io_next: {
    title: "Next Example",
    category: "Input",
    what: "Steps forward to the next handwritten digit in the current list.",
    why: "Quickly inspect how consistently the network handles different handwriting styles.",
  },
  io_digit_pick: {
    title: "Filter by Digit (0–9)",
    category: "Input",
    what: "Shows only real examples of the digit you choose (or all digits together).",
    why: "Great for testing a specific digit like '8' to see which parts confuse the network.",
  },
  io_draw_own: {
    title: "Draw or Upload Your Own",
    category: "Input",
    what: "Opens the interactive Probe canvas so you can draw your own digit or upload an image.",
    why: "Testing your own handwriting is the fastest way to understand what the network really learned.",
  },
  io_verdict: {
    title: "Right or Wrong Check",
    category: "Output",
    what: "Compares the network's top guess against the true label of the input example.",
    why: "During training, the loss shrinks by pushing mistakes like this toward the right answer.",
  },
  io_prob_bars: {
    title: "Class Confidence Bars",
    category: "Output",
    what: "Shows how strongly the network favors each digit from 0 to 9 for this input.",
    why: "A tall sage bar means high confidence; split bars mean the network is unsure between candidates.",
    formula: "p_i = softmax(logits)_i = exp(z_i) / Σ exp(z_j)",
  },
  ui_fidelity_low: {
    title: "Low Detail",
    category: "View",
    what: "Shows a compact slice of channels and neurons for a super clean overview.",
    why: "Best for grasping the big picture quickly without clutter.",
  },
  ui_fidelity_med: {
    title: "Medium Detail",
    category: "View",
    what: "Shows a balanced sample of real feature maps, kernels, and neurons.",
    why: "Good everyday balance between readability and seeing real internal structure.",
  },
  ui_fidelity_high: {
    title: "High Detail",
    category: "View",
    what: "Shows up to 32 channels and 64 neurons per layer with crisp real numbers.",
    why: "Great for inspecting how many different patterns a layer looks for.",
  },
  ui_fidelity_full: {
    title: "Full Exact Scale",
    category: "View",
    what: "Renders the entire real layer without hiding channels or neurons.",
    why: "Lets you see the true size of the network—nothing faked or omitted.",
  },
  ui_color_scale: {
    title: "Color Scale (Global / Layer)",
    category: "View",
    what: "Switches between one shared color scale across the whole network or each layer scaled on its own.",
    why: "Global mode makes the same shade of slate or vermilion mean the exact same number everywhere.",
  },
  ui_anim_toggle: {
    title: "Animate Sliding Windows",
    category: "View",
    what: "Plays or pauses the gentle stepping window on Conv and Pool layers.",
    why: "Static numbers stay calm; only sliding math operations move when you want to watch them step.",
  },
  ui_anim_speed: {
    title: "Animation Speed",
    category: "View",
    what: "Controls how fast sliding convolution kernels and pooling windows sweep across each matrix.",
    why: "Use 4×–16× to see the overall scan quickly, or drop to 1× to read every single calculation.",
  },
  ui_layer_prev: {
    title: "Previous Layer",
    category: "Navigate",
    what: "Smoothly glides the camera to the previous layer in the network.",
    why: "Walk step-by-step from raw input pixels to final probabilities.",
  },
  ui_layer_next: {
    title: "Next Layer",
    category: "Navigate",
    what: "Smoothly glides the camera to the next layer in the network.",
    why: "Watch how each layer transforms the exact numbers for the pinned example.",
  },
  ui_layer_select: {
    title: "Jump to Layer",
    category: "Navigate",
    what: "Lists every layer in execution order with its real output shape.",
    why: "Pick any layer to fly straight to its exact matrices and neurons.",
  },
  ui_drawer_inspector: {
    title: "Inspector Sheet",
    category: "Panel",
    what: "Shows distributions, activation curves, and optimizer stats for the selected layer.",
    why: "Complements the visual canvas with summary charts and exact numbers.",
  },
  ui_drawer_features: {
    title: "Feature Maps Strip",
    category: "Panel",
    what: "Shows a compact side-by-side filmstrip of conv kernels and feature maps.",
    why: "Handy for comparing patterns across channels quickly.",
  },
  ui_drawer_optimizer: {
    title: "Optimizer Telemetry",
    category: "Panel",
    what: "Shows training curves, gradient norms, and layer health across steps.",
    why: "Helps diagnose vanishing gradients, asleep neurons, or learning-rate issues.",
  },
};

const FALLBACK_EXPLAINER = {
  title: "Details",
  category: "Info",
  what: "A visual element inside the neural network inspector.",
  why: "Hover or click layers, lines, and controls to explore how data flows and learns.",
};

/**
 * Safe dictionary lookup — never throws.
 * @param {string} key
 * @returns {{title: string, category: string, what: string, why: string, formula?: string}}
 */
export function getExplainer(key) {
  if (!key) return { ...FALLBACK_EXPLAINER };
  const entry = EXPLAINER[key];
  if (entry) return entry;
  // Graceful humanized fallback for unknown keys
  const pretty = String(key)
    .replace(/^(op|concept|edge|ui|panel)_/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
  return {
    title: pretty || FALLBACK_EXPLAINER.title,
    category: "Info",
    what: FALLBACK_EXPLAINER.what,
    why: FALLBACK_EXPLAINER.why,
  };
}

function classifyOpKey(node) {
  if (!node) return "op_generic";
  const kind = String(node.op_kind || node.module_type || "").toLowerCase();
  const name = String(node.name || node.id || "").toLowerCase();

  if (node.is_head || kind.includes("head") || kind.includes("classifier")) return "op_head";
  if (kind.includes("input") || name === "input" || name === "x") return "op_input";
  if (kind.includes("standard") || kind.includes("normaliz")) return "op_standardize";
  if (kind.includes("flatten")) return "op_flatten";
  if (kind.includes("conv")) return "op_conv2d";
  if (kind.includes("batchnorm2d") || kind.includes("bn2d") || (node.is_norm && (node.output_shapes?.[0]?.length ?? 0) >= 3)) {
    return "op_batchnorm2d";
  }
  if (kind.includes("batchnorm") || node.is_norm) return "op_batchnorm1d";
  if (kind.includes("leakyrelu") || kind.includes("leaky_relu")) return "op_leakyrelu";
  if (kind.includes("gelu")) return "op_gelu";
  if (kind.includes("sigmoid")) return "op_sigmoid";
  if (kind.includes("tanh")) return "op_tanh";
  if (kind.includes("relu") || (node.is_activation && !kind)) return "op_relu";
  if (kind.includes("maxpool") || kind.includes("max_pool")) return "op_maxpool2d";
  if (kind.includes("avgpool") || kind.includes("avg_pool") || kind.includes("adaptiveavg")) return "op_avgpool2d";
  if (kind.includes("dropout2d")) return "op_dropout2d";
  if (kind.includes("dropout")) return "op_dropout";
  if (kind.includes("concat") || kind === "cat") return "op_concat";
  if (kind.includes("add") || node.is_merge) return "op_add";
  if (kind.includes("linear") || node.is_linear) return "op_linear";
  return "op_generic";
}

const NODE_SUBTITLES = {
  op_input: "Raw data enters here",
  op_standardize: "Centers & scales inputs",
  op_flatten: "Unrolls grid into a list",
  op_linear: "Weighs & mixes every clue",
  op_conv2d: "Finds edges & patterns",
  op_batchnorm1d: "Keeps numbers balanced",
  op_batchnorm2d: "Balances each pattern map",
  op_relu: "Turns off negative numbers",
  op_leakyrelu: "Shrinks negative numbers",
  op_gelu: "Smoothly filters small values",
  op_sigmoid: "Squashes values from 0 to 1",
  op_tanh: "Balances values −1 to +1",
  op_maxpool2d: "Shrinks by keeping strongest pixel",
  op_avgpool2d: "Shrinks by averaging neighbors",
  op_dropout: "Randomly rests neurons",
  op_dropout2d: "Randomly rests whole maps",
  op_add: "Adds shortcut + new signal",
  op_concat: "Joins parallel clues side-by-side",
  op_head: "Scores each possible answer (0–9)",
  op_generic: "Transforms incoming numbers",
};

/**
 * Short 3–6 word plain-English subtitle for drawing right under layer headers.
 * @param {object} node
 * @returns {string}
 */
export function getNodeSubtitle(node) {
  const key = classifyOpKey(node);
  return NODE_SUBTITLES[key] || NODE_SUBTITLES.op_generic;
}

/**
 * Plain-English 3-part card data for a DAG layer node + live telemetry.
 * @param {object} node
 * @param {object|null} nodeState
 */
export function getNodeExplainer(node, nodeState) {
  const key = classifyOpKey(node);
  const base = getExplainer(key);
  const subtitle = NODE_SUBTITLES[key] || NODE_SUBTITLES.op_generic;
  const outShape = node?.output_shapes?.[0] ?? node?.output_shape;
  const inShape = node?.input_shapes?.[0] ?? node?.input_shape;
  const wStats = nodeState?.w_stats;
  const gStats = nodeState?.g_stats;
  const aStats = nodeState?.a_stats;
  const deadPct = nodeState?.dead_relu_pct;

  const rows = [];
  if (node?.params > 0) {
    rows.push(["Tunable knobs", formatParamCount(node.params), "slate"]);
  }
  if (inShape && outShape) {
    rows.push(["Data shape", `${formatShape(inShape)} → ${formatShape(outShape)}`, ""]);
  } else if (outShape) {
    rows.push(["Output shape", formatShape(outShape), ""]);
  }
  if (aStats?.mean !== undefined && Number.isFinite(aStats.mean)) {
    rows.push(["Average strength", formatSci(aStats.mean), "ochre"]);
  }
  if (wStats?.l2 !== undefined && Number.isFinite(wStats.l2)) {
    rows.push(["Weight size", formatSci(wStats.l2), "slate"]);
  }
  if (gStats?.l2 !== undefined && Number.isFinite(gStats.l2)) {
    rows.push(["How strongly it learns", formatSci(gStats.l2), "vermilion"]);
  }
  if (deadPct !== undefined && deadPct !== null && Number.isFinite(deadPct)) {
    rows.push(["% of asleep neurons", `${deadPct.toFixed(1)}%`, deadPct > 25 ? "vermilion" : "sage"]);
  }

  let why = base.why;
  if (deadPct !== undefined && deadPct !== null && Number.isFinite(deadPct) && deadPct > 40) {
    why = `${base.why} Heads up: ${deadPct.toFixed(0)}% of these neurons are currently asleep (outputting 0).`;
  }

  return {
    title: node?.name || node?.id || base.title,
    category: base.title,
    subtitle,
    what: base.what,
    why,
    formula: base.formula || null,
    rows,
  };
}

/**
 * Plain-English 3-part card data for a DAG edge.
 */
export function getEdgeExplainer(edge, srcNode, dstNode, gradNorm) {
  const kind = String(edge?.kind || "flow").toLowerCase();
  const key =
    kind === "skip"
      ? "edge_skip"
      : kind === "concat"
        ? "edge_concat"
        : kind === "branch"
          ? "edge_branch"
          : "edge_flow";
  const base = getExplainer(key);

  const rows = [
    ["From", srcNode?.name || edge?.src || "—", ""],
    ["To", dstNode?.name || edge?.dst || "—", ""],
  ];
  if (edge?.tensor_shape) {
    rows.push(["Data size", formatShape(edge.tensor_shape), ""]);
  }
  if (gradNorm !== null && gradNorm !== undefined && Number.isFinite(gradNorm)) {
    rows.push(["Learning signal", formatSci(gradNorm), "vermilion"]);
  }

  return {
    title: base.title,
    category: base.category,
    subtitle: null,
    what: base.what,
    why: base.why,
    formula: base.formula || null,
    rows,
  };
}

/**
 * Plain-English 3-part card data for an individual hovered neuron.
 */
export function getNeuronExplainer(node, info = {}) {
  const base = getExplainer("concept_neuron");
  const isInput = info.role === "input" || info.side === "in";
  const label = info.label || (isInput ? `Input #${(info.index ?? 0) + 1}` : `Neuron #${(info.index ?? 0) + 1}`);
  const layerName = node?.name || node?.id || "this layer";
  const rows = [["Layer", layerName, ""]];

  if (info.value !== undefined && info.value !== null && Number.isFinite(info.value)) {
    rows.push(["Current signal", formatSci(info.value), "ochre"]);
  }
  if (info.bias !== undefined && info.bias !== null && Number.isFinite(info.bias)) {
    rows.push(["Starting offset (bias)", formatSci(info.bias), "slate"]);
  }
  if (info.degree !== undefined && Number.isFinite(info.degree)) {
    rows.push(["Connections", String(info.degree), ""]);
  }

  return {
    title: label,
    category: isInput ? "Input Clue" : "Neuron",
    subtitle: isInput ? `Feeds into ${layerName}` : `Lives in ${layerName}`,
    what: isInput
      ? `Brings one incoming number into ${layerName} so connected neurons can weigh how useful it is.`
      : base.what,
    why: base.why,
    formula: isInput ? "xᵢ" : base.formula,
    rows,
  };
}

/**
 * Plain-English 3-part card data for an individual hovered weight connection.
 */
export function getWeightExplainer({ srcLabel, dstLabel, weight, grad } = {}) {
  const w = Number(weight);
  const isNeg = Number.isFinite(w) && w < 0;
  const base = getExplainer(isNeg ? "concept_weight_neg" : "concept_weight_pos");
  const absW = Number.isFinite(w) ? Math.abs(w) : 0;
  const strength =
    absW > 0.6 ? "Very strong" : absW > 0.25 ? "Moderate" : absW > 0.05 ? "Gentle" : "Very faint";

  const rows = [];
  if (srcLabel && dstLabel) {
    rows.push(["Connection", `${srcLabel} → ${dstLabel}`, ""]);
  }
  if (Number.isFinite(w)) {
    rows.push(["Weight value", formatSci(w), isNeg ? "vermilion" : "slate"]);
    rows.push(["Vote strength", strength, isNeg ? "vermilion" : "slate"]);
  }
  if (grad !== undefined && grad !== null && Number.isFinite(Number(grad))) {
    rows.push(["Latest nudge", formatSci(Number(grad)), "vermilion"]);
  }

  return {
    title: isNeg ? "Opposing Vote (−)" : "Supporting Vote (+)",
    category: "Weight",
    subtitle: srcLabel && dstLabel ? `${srcLabel} → ${dstLabel}` : null,
    what: base.what,
    why: base.why,
    formula: Number.isFinite(w) ? `x × (${w.toFixed(3)})` : "x × w",
    rows,
  };
}
