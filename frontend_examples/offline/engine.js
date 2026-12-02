/**
 * Offline prediction engine for the symptoms checker.
 *
 * Runs both models on the device, with no server:
 * - text: symptom extraction, random forest and rule-based scorer,
 *   following the same steps as api.py's /predict
 * - image: the ONNX image model through ONNX Runtime Web,
 *   following the same steps as api.py's /predict-image
 *
 * The model files are produced by export_offline.py.
 */
(function (root) {
    'use strict';

    // Same values as symptom_extractor.py and api.py
    const MATCHED_MARKER = ' | ';
    const WORD_CHAR = '[\\p{L}\\p{N}\\p{M}_]';
    const MODEL_WEIGHT = 0.35;

    let textModel = null;
    let imageModel = null;

    // ------------------------------------------------------------------
    // Loading
    // ------------------------------------------------------------------

    /**
     * Prepare the contents of text_model.json for fast predictions.
     * @param {Object} data - Parsed text_model.json
     */
    function setTextModel(data) {
        const symptomToIndex = new Map(data.vocab.map((symptom, i) => [symptom, i]));

        // Exact-match patterns, longest phrase first (already sorted by the export)
        const phrasePatterns = data.match_phrases.map(([phrase, symptom]) => ({
            pattern: new RegExp(`(?<!${WORD_CHAR})${escapeRegExp(phrase)}(?!${WORD_CHAR})`, 'gu'),
            symptom
        }));

        textModel = { ...data, symptomToIndex, phrasePatterns };
    }

    /**
     * Load text_model.json once.
     * @param {string} baseUrl - URL of the folder holding the offline files
     */
    async function loadTextModel(baseUrl) {
        if (textModel) return;
        const response = await fetch(new URL('text_model.json', baseUrl));
        if (!response.ok) throw new Error('Offline text model could not be loaded');
        setTextModel(await response.json());
    }

    /**
     * Load image_model.json and the ONNX image model once.
     * @param {string} baseUrl - URL of the folder holding the offline files
     */
    async function loadImageModel(baseUrl) {
        if (imageModel) return;
        if (!root.ort) throw new Error('ONNX Runtime is not available');

        root.ort.env.wasm.wasmPaths = new URL('ort/', baseUrl).href;
        root.ort.env.wasm.numThreads = 1;  // Multi-threading needs special server headers

        const infoResponse = await fetch(new URL('image_model.json', baseUrl));
        if (!infoResponse.ok) throw new Error('Offline image model could not be loaded');
        const info = await infoResponse.json();

        const session = await root.ort.InferenceSession.create(
            new URL('image_model.onnx', baseUrl).href,
            { executionProviders: ['wasm'] }
        );

        imageModel = { info, session };
    }

    // ------------------------------------------------------------------
    // Symptom extraction (symptom_extractor.py)
    // ------------------------------------------------------------------

    function escapeRegExp(text) {
        return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    function normalizeText(text) {
        if (!text) return '';
        let normalized = text.toLowerCase().trim();
        normalized = normalized.replace(/_/g, ' ');
        normalized = normalized.replace(/(?<![\p{L}\p{N}\p{M}_])-(?![\p{L}\p{N}\p{M}_])/gu, ' ');
        normalized = normalized.replace(/[^\p{L}\p{N}\p{M}_\s-]/gu, ' ');
        normalized = normalized.replace(/\s+/g, ' ');
        return normalized.trim();
    }

    /**
     * Similarity of two strings from 0 to 100, as rapidfuzz's fuzz.ratio.
     */
    function fuzzRatio(a, b) {
        const s1 = Array.from(a);
        const s2 = Array.from(b);
        const lensum = s1.length + s2.length;
        if (lensum === 0) return 100;

        // Longest common subsequence length
        let previous = new Array(s2.length + 1).fill(0);
        for (let i = 1; i <= s1.length; i++) {
            const current = new Array(s2.length + 1).fill(0);
            for (let j = 1; j <= s2.length; j++) {
                current[j] = s1[i - 1] === s2[j - 1]
                    ? previous[j - 1] + 1
                    : Math.max(previous[j], current[j - 1]);
            }
            previous = current;
        }

        const distance = lensum - 2 * previous[s2.length];
        return 100 * (1 - distance / lensum);
    }

    function exactMatchSymptoms(normalizedText) {
        const matched = new Set();
        let remainingText = normalizedText;

        for (const { pattern, symptom } of textModel.phrasePatterns) {
            if (remainingText.search(pattern) !== -1) {
                matched.add(symptom);
                remainingText = remainingText.replace(pattern, MATCHED_MARKER);
            }
        }

        return { matched, remainingText };
    }

    function fuzzyMatchSymptoms(normalizedText, excludeExact) {
        const matched = new Set();

        // Remaining symptoms grouped by number of words
        const remainingByLength = new Map();
        for (const [symptom, phrase] of Object.entries(textModel.symptom_phrases)) {
            if (excludeExact.has(symptom)) continue;
            const size = phrase.split(/\s+/).filter(Boolean).length;
            if (!remainingByLength.has(size)) remainingByLength.set(size, new Map());
            remainingByLength.get(size).set(phrase, symptom);
        }

        for (const segment of normalizedText.split(MATCHED_MARKER)) {
            const words = segment.split(/\s+/).filter(Boolean);

            for (const [size, candidates] of remainingByLength) {
                for (let start = 0; start + size <= words.length; start++) {
                    const chunk = words.slice(start, start + size).join(' ');
                    if (Array.from(chunk).length < 3) continue;

                    let bestPhrase = null;
                    let bestScore = -1;
                    for (const phrase of candidates.keys()) {
                        const score = fuzzRatio(chunk, phrase);
                        if (score >= textModel.fuzzy_threshold && score > bestScore) {
                            bestPhrase = phrase;
                            bestScore = score;
                        }
                    }

                    if (bestPhrase !== null) matched.add(candidates.get(bestPhrase));
                }
            }
        }

        return matched;
    }

    /**
     * Extract vocabulary symptoms from free text.
     * @param {string} text - User's description
     * @returns {string[]} Sorted canonical symptom names
     */
    function extractSymptoms(text) {
        if (!text || !text.trim()) return [];

        const normalizedText = normalizeText(text);
        if (!normalizedText) return [];

        const { matched, remainingText } = exactMatchSymptoms(normalizedText);
        const fuzzy = fuzzyMatchSymptoms(remainingText, matched);

        return [...new Set([...matched, ...fuzzy])].sort();
    }

    // ------------------------------------------------------------------
    // Text prediction (api.py /predict)
    // ------------------------------------------------------------------

    function randomForestProbabilities(features) {
        const probabilities = new Array(textModel.diseases.length).fill(0);

        for (const tree of textModel.trees) {
            let node = 0;
            while (tree.left[node] !== -1) {
                node = features[tree.feature[node]] <= tree.threshold[node]
                    ? tree.left[node]
                    : tree.right[node];
            }
            for (const [diseaseIndex, probability] of tree.value[node]) {
                probabilities[diseaseIndex] += probability;
            }
        }

        return probabilities.map(p => p / textModel.trees.length);
    }

    function scorerProbabilities(symptoms) {
        const severity = textModel.symptom_severity;
        const symptomSet = new Set(symptoms.map(s => s.toLowerCase().trim()));
        const scored = [];

        textModel.diseases.forEach((disease, index) => {
            const diseaseSymptoms = (textModel.disease_symptom_map[disease] || []).map(s => s.toLowerCase().trim());
            if (diseaseSymptoms.length === 0) return;

            const diseaseSet = new Set(diseaseSymptoms);
            const matchedList = [...symptomSet].filter(s => diseaseSet.has(s));
            if (matchedList.length === 0) return;

            const weight = s => (s in severity ? severity[s] : 1.0);
            const matchedWeight = matchedList.reduce((sum, s) => sum + weight(s), 0);
            const totalWeight = diseaseSymptoms.reduce((sum, s) => sum + weight(s), 0) + 1e-6;

            const baseScore = matchedWeight / totalWeight;
            const lengthFactor = matchedList.length / Math.max(1, diseaseSet.size);
            let score = baseScore * 0.7 + lengthFactor * 0.3;

            const extraCount = symptomSet.size - matchedList.length;
            if (extraCount > 0) score *= 1 / (1 + 0.05 * extraCount);

            scored.push({ index, score });
        });

        const probabilities = new Array(textModel.diseases.length).fill(0);
        const expScores = scored.map(item => Math.exp(item.score));
        const sumExp = expScores.reduce((a, b) => a + b, 0);
        scored.forEach((item, i) => { probabilities[item.index] = expScores[i] / sumExp; });

        return probabilities;
    }

    function ensemble(modelProbs, scorerProbs) {
        const normalize = probs => {
            const sum = probs.reduce((a, b) => a + b, 0);
            return sum > 0 ? probs.map(p => p / sum) : probs;
        };
        const model = normalize(modelProbs);
        const scorer = normalize(scorerProbs);
        return model.map((p, i) => MODEL_WEIGHT * p + (1 - MODEL_WEIGHT) * scorer[i]);
    }

    function calculateSeverity(symptoms) {
        const weights = symptoms
            .filter(s => s in textModel.symptom_severity)
            .map(s => textModel.symptom_severity[s]);
        if (weights.length === 0) return 'Low';

        const maxWeight = Math.max(...weights);
        const thresholds = textModel.severity_thresholds;
        if (maxWeight >= thresholds.critical) return 'Critical';
        if (maxWeight >= thresholds.high) return 'High';
        if (maxWeight >= thresholds.medium) return 'Medium';
        return 'Low';
    }

    /**
     * Format like Python's f"{probability:.1%}": an exact half such as 77.25
     * rounds to the even digit (77.2), where toFixed would round up.
     */
    function formatPercent(probability) {
        const percent = probability * 100;
        const tenths = percent * 10;
        if (Number.isInteger(tenths - 0.5)) {
            const even = Math.floor(tenths) % 2 === 0 ? Math.floor(tenths) : Math.ceil(tenths);
            return `${(even / 10).toFixed(1)}%`;
        }
        return `${percent.toFixed(1)}%`;
    }

    function displayText(predictions) {
        if (predictions.length === 0) return 'No diseases predicted based on your symptoms.';
        const top = predictions[0];
        const phrase = predictions.length === 1 ? 'you may have' : 'the most likely condition is';
        return `Based on your symptoms, ${phrase} ${top.disease} (probability: ${formatPercent(top.prob)}, severity: ${top.severity}).`;
    }

    /**
     * Predict diseases from a text description, entirely on the device.
     * @param {string} text - User's description of symptoms
     * @param {string} language - Language code (results are in English)
     * @returns {Object} Response in the same shape as the API's /predict
     */
    function predictText(text, language) {
        if (!textModel) throw new Error('Offline text model is not loaded');

        const symptoms = extractSymptoms(text);
        const response = {
            input_text: text,
            input_text_user_lang: text,
            symptoms,
            predictions: [],
            language,
            display_text: displayText([])
        };
        if (symptoms.length === 0) return response;

        const features = textModel.vocab.map(() => 0);
        for (const symptom of symptoms) {
            if (textModel.symptomToIndex.has(symptom)) features[textModel.symptomToIndex.get(symptom)] = 1;
        }

        const finalProbs = ensemble(randomForestProbabilities(features), scorerProbabilities(symptoms));

        // Top 3 by probability
        const top = finalProbs
            .map((prob, index) => ({ prob, index }))
            .sort((a, b) => b.prob - a.prob || a.index - b.index)
            .slice(0, 3);

        const severity = calculateSeverity(symptoms);
        const symptomDescriptions = {};
        for (const symptom of symptoms) {
            if (symptom in textModel.symptom_descriptions) {
                symptomDescriptions[symptom] = textModel.symptom_descriptions[symptom];
            }
        }

        response.predictions = top.map(({ prob, index }) => {
            const disease = textModel.diseases[index];
            return {
                disease,
                prob,
                severity,
                precautions: textModel.disease_precautions[disease] || [],
                symptom_descriptions: symptomDescriptions
            };
        });
        response.display_text = displayText(response.predictions);

        return response;
    }

    // ------------------------------------------------------------------
    // Image prediction (api.py /predict-image)
    // ------------------------------------------------------------------

    /**
     * Round like Python's round(): halves go to the even neighbour.
     */
    function roundHalfEven(x) {
        const floor = Math.floor(x);
        const diff = x - floor;
        if (diff > 0.5) return floor + 1;
        if (diff < 0.5) return floor;
        return floor % 2 === 0 ? floor : floor + 1;
    }

    /**
     * Resize so the shorter side is 256, crop the centre 224x224 and
     * normalise, as image_model.py does for evaluation.
     */
    async function imageToTensor(file) {
        const size = imageModel.info.image_size;
        const bitmap = await createImageBitmap(file);

        const shortSide = Math.min(bitmap.width, bitmap.height);
        const longSide = Math.max(bitmap.width, bitmap.height);
        const resizedLong = Math.floor(256 * longSide / shortSide);
        const width = bitmap.width <= bitmap.height ? 256 : resizedLong;
        const height = bitmap.width <= bitmap.height ? resizedLong : 256;

        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext('2d');
        context.imageSmoothingEnabled = true;
        context.imageSmoothingQuality = 'high';
        context.drawImage(bitmap, 0, 0, width, height);
        bitmap.close();

        const left = roundHalfEven((width - size) / 2);
        const top = roundHalfEven((height - size) / 2);
        const pixels = context.getImageData(left, top, size, size).data;

        const { mean, std } = imageModel.info;
        const area = size * size;
        const data = new Float32Array(3 * area);
        for (let i = 0; i < area; i++) {
            for (let c = 0; c < 3; c++) {
                data[c * area + i] = (pixels[i * 4 + c] / 255 - mean[c]) / std[c];
            }
        }

        return new root.ort.Tensor('float32', data, [1, 3, size, size]);
    }

    /**
     * Predict diseases from a photo, entirely on the device.
     * @param {File} file - Image chosen by the user
     * @param {string} language - Language code (results are in English)
     * @returns {Object} Response in the same shape as the API's /predict-image
     */
    async function predictImage(file, language) {
        if (!imageModel) throw new Error('Offline image model is not loaded');

        const outputs = await imageModel.session.run({ image: await imageToTensor(file) });
        const logits = Array.from(outputs.logits.data);

        // Softmax
        const maxLogit = Math.max(...logits);
        const exps = logits.map(x => Math.exp(x - maxLogit));
        const sum = exps.reduce((a, b) => a + b, 0);

        const predictions = exps
            .map((e, index) => ({ prob: e / sum, info: imageModel.info.classes[index] }))
            .sort((a, b) => b.prob - a.prob)
            .slice(0, 3)
            .map(({ prob, info }) => ({
                disease: info.disease,
                prob,
                severity: '',
                precautions: info.precautions,
                symptom_descriptions: {},
                cause: info.cause
            }));

        const top = predictions[0];
        let text = `Based on the image, the most likely condition is ${top.disease} (probability: ${formatPercent(top.prob)}).`;
        if (top.cause) text += ` Probable cause: ${top.cause}.`;

        return {
            input_text: '[image]',
            input_text_user_lang: '[image]',
            symptoms: [],
            predictions,
            language,
            display_text: text
        };
    }

    root.OfflineEngine = {
        loadTextModel,
        loadImageModel,
        setTextModel,
        extractSymptoms,
        predictText,
        predictImage
    };
})(typeof window !== 'undefined' ? window : globalThis);
