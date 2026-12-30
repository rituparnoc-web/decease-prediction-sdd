import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { ProbabilityEntry, ThresholdResult } from "../api/types";
import { ProbabilityBars } from "./ProbabilityBars";

const binary: ProbabilityEntry[] = [
  { class_id: 1, label: "yes", display_label: "Yes label", probability: 0.2 },
  { class_id: 0, label: "no", display_label: "No label", probability: 0.8 },
];

const threshold: ThresholdResult = {
  value: 0.1153,
  rule: "validation selected",
  positive_class: 1,
  positive_probability: 0.2,
  meets_threshold: true,
};

describe("ProbabilityBars", () => {
  it("lists classes in class order with every value written as text", () => {
    render(<ProbabilityBars probabilities={binary} predictedClass={0} threshold={null} />);
    const items = within(screen.getByRole("list", { name: "Estimated class probability" })).getAllByRole("listitem");
    expect(items.map((item) => item.querySelector(".prob__class")?.textContent)).toEqual(["Class 0", "Class 1"]);
    expect(items[0]).toHaveTextContent("80.0%");
    expect(items[1]).toHaveTextContent("20.0%");
  });

  it("marks only the predicted class, in text rather than colour alone", () => {
    render(<ProbabilityBars probabilities={binary} predictedClass={0} threshold={null} />);
    expect(screen.getAllByText("Predicted")).toHaveLength(1);
    expect(screen.getAllByRole("listitem")[0]).toHaveTextContent("Predicted");
    expect(screen.queryByText(/Decision threshold/)).not.toBeInTheDocument();
  });

  it("draws the threshold marker on the positive class and states whether it is met", () => {
    const { container } = render(<ProbabilityBars probabilities={binary} predictedClass={1} threshold={threshold} />);
    const markers = container.querySelectorAll<HTMLElement>(".prob__threshold");
    expect(markers).toHaveLength(1);
    expect(markers[0]!.style.left).toBe("11.53%");
    expect(markers[0]!.closest("li")).toHaveTextContent("Class 1");
    expect(screen.getByText(/Decision threshold for Class 1: 11.53%\./)).toHaveTextContent(
      "Class 1 probability meets or exceeds it.",
    );
  });

  it("states when the positive class is below the threshold", () => {
    render(
      <ProbabilityBars
        probabilities={binary}
        predictedClass={0}
        threshold={{ ...threshold, meets_threshold: false, positive_probability: 0.05 }}
      />,
    );
    expect(screen.getByText(/Decision threshold for Class 1/)).toHaveTextContent("Class 1 probability is below it.");
  });

  it("keeps a tiny probability visible and hides the decorative track from assistive technology", () => {
    const { container } = render(
      <ProbabilityBars
        probabilities={[
          { class_id: 0, label: "a", display_label: "A", probability: 1 },
          { class_id: 1, label: "b", display_label: "B", probability: 0 },
        ]}
        predictedClass={0}
        threshold={null}
      />,
    );
    const fills = container.querySelectorAll<HTMLElement>(".prob__fill");
    expect(fills[0]!.style.width).toBe("100%");
    expect(fills[1]!.style.width).toBe("0.6%");
    container.querySelectorAll(".prob__track").forEach((track) => expect(track).toHaveAttribute("aria-hidden", "true"));
  });
});
