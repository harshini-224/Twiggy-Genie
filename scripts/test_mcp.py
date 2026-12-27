
import asyncio
import json
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


def print_result(title, result):
    print(f"\n========== {title} ==========")

    if result.isError:
        print("ERROR:", result.content[0].text)
        return None

    if result.content and result.content[0].type == "text":
        try:
            data = json.loads(result.content[0].text)
            print(json.dumps(data, indent=4, ensure_ascii=False))
            return data
        except json.JSONDecodeError:
            print(result.content[0].text)
            return None

    print(result)
    return None


async def main():

    access_token = os.getenv("TWIGGY_TOKEN")

    if not access_token:
        print("TWIGGY_TOKEN is not set.")
        return

    async with streamablehttp_client(
        "http://127.0.0.1:8000/mcp"
    ) as (read_stream, write_stream, _):

        async with ClientSession(read_stream, write_stream) as session:

            await session.initialize()

            # 1. List all registered tools
            tools = await session.list_tools()

            print("\n========== AVAILABLE MCP TOOLS ==========")

            for tool in tools.tools:
                print("-", tool.name)

            # 2. Search restaurants
            result = await session.call_tool(
                "search_restaurants",
                arguments={
                    "access_token": access_token,
                    "city": "Bengaluru"
                }
            )

            if print_result("RESTAURANTS", result) is None:
                if result.isError:
                    return

            # 3. Get restaurant menu
            result = await session.call_tool(
                "get_menu",
                arguments={
                    "access_token": access_token,
                    "restaurant_id": "R001"
                }
            )

            menu_data = print_result("RESTAURANT MENU", result)

            if result.isError:
                return

            # 4. View existing cart
            result = await session.call_tool(
                "view_cart",
                arguments={
                    "access_token": access_token
                }
            )

            cart_data = print_result("CURRENT CART", result)

            if result.isError or cart_data is None:
                return

            # 5. Add dish to cart if it is not already present
            existing_dish_ids = [
                item["dish_id"]
                for item in cart_data.get("items", [])
            ]

            if "D0001" not in existing_dish_ids:

                result = await session.call_tool(
                    "add_to_cart",
                    arguments={
                        "access_token": access_token,
                        "dish_id": "D0001",
                        "quantity": 1
                    }
                )

                add_data = print_result("ADD TO CART", result)

                if result.isError or add_data is None:
                    print("Could not add dish. Stopping tests.")
                    return

            else:
                print("\nD0001 is already present in your cart.")
                print("Skipping duplicate addition.")

            # 6. View updated cart
            result = await session.call_tool(
                "view_cart",
                arguments={
                    "access_token": access_token
                }
            )

            cart_data = print_result("UPDATED CART", result)

            if result.isError or cart_data is None:
                return

            if cart_data.get("item_count", 0) == 0:
                print("Cart is empty. Cannot preview order.")
                return

            # 7. Preview order
            result = await session.call_tool(
                "preview_order",
                arguments={
                    "access_token": access_token
                }
            )

            preview_data = print_result("ORDER PREVIEW", result)

            if result.isError or preview_data is None:
                print("Preview failed. Check the error above.")
                return

            confirmation_id = preview_data.get("confirmation_id")

            if not confirmation_id:
                print("No confirmation ID received.")
                return

            # 8. Ask for explicit order confirmation
            print("\nOrder total: ₹", preview_data["total"])
            print("Confirmation ID:", confirmation_id)

            confirm = input(
                "\nDo you want to place this order? Type YES: "
            ).strip()

            if confirm != "YES":
                print("Order not placed.")
                return

            high_value_confirm = False

            # Additional confirmation for orders above ₹2000
            if preview_data["total"] > 2000:

                extra = input(
                    "\nOrder exceeds ₹2000. "
                    "Confirm again? Type YES: "
                ).strip()

                if extra != "YES":
                    print("High-value order not placed.")
                    return

                high_value_confirm = True

            # 9. Place order
            result = await session.call_tool(
                "place_order",
                arguments={
                    "access_token": access_token,
                    "confirmation_id": confirmation_id,
                    "confirm_order": True,
                    "confirm_high_value": high_value_confirm
                }
            )

            order_data = print_result("PLACE ORDER", result)

            if result.isError or order_data is None:
                print("Order placement failed.")
                return

            order_id = order_data.get("order_id")

            if not order_id:
                print("Order ID not received.")
                return

            # 10. Track order
            result = await session.call_tool(
                "track_order",
                arguments={
                    "access_token": access_token,
                    "order_id": order_id
                }
            )

            print_result("TRACK ORDER", result)

            # 11. Optional cancellation test
            cancel = input(
                "\nDo you want to test cancellation? Type YES: "
            ).strip()

            if cancel == "YES":

                result = await session.call_tool(
                    "cancel_order",
                    arguments={
                        "access_token": access_token,
                        "order_id": order_id
                    }
                )

                print_result("CANCEL ORDER", result)


if __name__ == "__main__":
    asyncio.run(main())
