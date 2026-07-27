"""
Synthetic bidders.

Two fields describe what a bidder wants, and the split is load-bearing:

  interests  - HIDDEN ground truth. Drives score_item_for_bidder and therefore
               value_bundle. Never shown to an agent, never given to a retriever.
  profile    - the only VISIBLE description. Natural-language, written the way a
               real buyer would describe their business: it states the use case
               and, critically, the COMPLEMENTARITIES that value_bundle rewards
               ("an empty case is dead stock", "those three arriving together
               are worth far more than the sum bought apart").

The profiles are written the way a trade buyer would actually write them:
concrete product words, plus an explicit statement of the complementarities
that value_bundle rewards.

That second part is the important one. The hidden valuation pays 1.15x to 1.35x
for particular combinations. Earlier versions of these profiles never mentioned
that, which meant an agent was being marked on information it had never been
given. Its shortfall looked like a reasoning failure when it was really an
information failure.

One approach was tried and rejected: obfuscating the profiles, avoiding every
product noun so lexical retrieval could not match on them. Two things were
wrong with it. It broke semantic retrieval as well, because an embedding of
"whatever performs the arithmetic" sits nowhere near "Dell PowerEdge R730". And
handicapping the query side is rigging the retrieval comparison rather than
measuring it. Vocabulary mismatch belongs on the item side, where the
spec/display split in the large catalogue already provides it honestly.

What keeps the comparison fair is not obfuscation. It is the rule that
retrievers read only visible text. See matching.relevance_lexical, which builds
its query from profile and never touches interests.
"""

SYNTHETIC_BIDDERS = [
  {
    "bidder_id": 1,
    "name": "Server Refurbisher",
    "profile": (
      "I refurbish decommissioned rack servers and resell them to small "
      "businesses as complete working machines. A bare chassis barely sells - "
      "what I need is servers together with the memory and processors that go "
      "inside them, and adding a network card to the build lets me charge a "
      "clear premium on top. Loose components are still worth something to me "
      "if they match stock I already hold."
    ),
    "interests": ["server", "ram", "cpu", "nic"],
    "archetype": "refurbisher",
    "budget_cents": 145000,
  },
  {
    "bidder_id": 2,
    "name": "Network Reseller",
    "profile": (
      "I supply small internet providers and office refits with used network "
      "equipment. Switches and routers are my core trade, and they move far "
      "quicker when I can pair a switch with the network cards customers need "
      "to attach their hosts to it. I also buy rack PDUs, because whoever takes "
      "the switching gear usually wants the power distribution that feeds it in "
      "the same lot."
    ),
    "interests": ["switch", "router", "nic", "pdu"],
    "archetype": "network",
    "budget_cents": 95000,
  },
  {
    "bidder_id": 3,
    "name": "Infra Buyer",
    "profile": (
      "I fit out small on-premise server rooms end to end. My ideal purchase is "
      "a complete rack: the cabinet itself, a UPS to ride through outages, and "
      "a PDU to feed the equipment inside. Those three together are worth far "
      "more to me than any one of them bought alone, because it means I can "
      "finish an installation in a single visit. A rack that already has "
      "servers mounted in it also saves me sourcing them separately."
    ),
    "interests": ["rack", "ups", "pdu", "server"],
    "archetype": "infra",
    "budget_cents": 165000,
  },
  {
    "bidder_id": 4,
    "name": "Storage Buyer",
    "profile": (
      "I resell bulk storage systems to media and archive customers. My buyers "
      "want something that arrives ready to fill: an empty disk shelf or NAS "
      "chassis is a slow sell on its own, and loose SAS drives or SSD lots "
      "fetch well under half of what the same parts make when I can ship them "
      "already populated inside a chassis."
    ),
    "interests": ["storage", "nas", "disk", "drive", "ssd"],
    "archetype": "storage",
    "budget_cents": 105000,
  },
  {
    "bidder_id": 5,
    "name": "Part recycler",
    "profile": (
      "I strip end-of-life equipment and sell individual spares to independent "
      "repair shops. My best lines are redundant PSUs, fan modules, server "
      "motherboards and RAID controller cards. Repair shops rarely want just "
      "one category - a mixed lot covering three or more of these reliably "
      "fetches a clear premium over the same parts sold piecemeal."
    ),
    "interests": ["psu", "fan", "motherboard", "raid"],
    "archetype": "recycler",
    "budget_cents": 70000,
  },
]
