import { render } from "@testing-library/react";
import { expect, it } from "vitest";
import { axeViolations } from "./helpers";

it("axe helper flags a genuinely inaccessible fragment", async () => {
  const { container } = render(
    <div>
      <img src="x.png" />
      <input type="text" />
    </div>,
  );
  const violations = await axeViolations(container);
  expect(violations.join(" ")).toMatch(/image-alt/);
  expect(violations.join(" ")).toMatch(/label/);
});
