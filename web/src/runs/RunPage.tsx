import { useParams } from "react-router";

// Placeholder until Task 11 writes the run page.
export function RunPage() {
  const { runId } = useParams();
  return (
    <p>
      Run <code>{runId}</code>
    </p>
  );
}
