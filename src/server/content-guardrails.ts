import {applyStrategy, detectCreditCard, detectEmail} from "langchain";

type SensitiveType = "email" | "credit_card";

const detectors = [
    {type: "email", detect: detectEmail},
    {type: "credit_card", detect: detectCreditCard},
] as const;

export function detectSensitiveContent(text: string): SensitiveType[] {
    return detectors.filter(({detect}) => detect(text).length > 0).map(({type}) => type);
}

export function redactSensitiveContent(text: string): {text: string; types: SensitiveType[]} {
    const types: SensitiveType[] = [];
    for (const {type, detect} of detectors) {
        const matches = detect(text);
        if (matches.length > 0) {
            types.push(type);
            text = applyStrategy(text, matches, "redact", type);
        }
    }
    return {text, types};
}
