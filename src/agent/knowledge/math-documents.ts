export type MathDocument = {
    id: string;
    title: string;
    keywords: string[];
    content: string;
};

export const MATH_DOCUMENTS: MathDocument[] = [
    {
        id: "distributive-property",
        title: "Distributive property",
        keywords: ["distributive", "distribute", "distribution"],
        content: "Multiplication distributes over addition: a × (b + c) = (a × b) + (a × c). For example, 3 × (4 + 2) = 3 × 4 + 3 × 2 = 18.",
    },
    {
        id: "commutative-property",
        title: "Commutative property",
        keywords: ["commutative", "commute", "commutativity"],
        content: "The order of factors does not change their product: a × b = b × a. For example, 3 × 4 = 4 × 3 = 12.",
    },
    {
        id: "associative-property",
        title: "Associative property",
        keywords: ["associative", "associate", "associativity", "grouping"],
        content: "The grouping of factors does not change their product: (a × b) × c = a × (b × c).",
    },
];
